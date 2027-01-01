import asyncio
import json
import os
import signal
import time
import uuid
from functools import partial

from aiohttp import web
from jinja2 import TemplateError

from qweninfer.api.tool_calling.parser import ToolParser
from qweninfer.api.tool_calling.parser import prepare as prepare_tools
from qweninfer.engine.controls import Controls
from qweninfer.engine.runtime import Runtime
from qweninfer.engine.scheduler import (
    CONTEXT,
    PAGE,
    PolicyError,
    Queue,
    Request,
    policy_snapshot,
)
from qweninfer.models.qwen38.frontend import Frontend

from .paths import api_path, normalize_prefix
from .protocol import (
    ByteTokens,
    TextStream,
    chat_options,
    check_ids,
    remove_unknown_fields,
    tenant_keys,
    validate,
)
from .reasoning import ReasoningParser, aliases, reasoning_mode
from .structured import Compiler, StructuredStream, response_schema
from .transport import ClientIO, terminate
from .unsupported import log_unsupported

MODEL = "qwen3.6"


def stream_data(value):
    return (
        b"data: "
        + json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
        + b"\n\n"
    )


def tool_delta(base, delta, finish=None, **extra):
    choice = dict(index=0, delta=delta, finish_reason=finish)
    return stream_data(dict(**base, **extra, choices=[choice]))


def failure(status, message, reason):
    return web.json_response(
        {"error": {"message": message, "type": reason}}, status=status
    )


class Service:
    def __init__(self, args, runtime, frontend, *, keys=None):
        self.args, self.native, self.front = args, runtime, frontend
        self.table = ByteTokens(frontend.tokens)
        self.compiler = Compiler(frontend.tokens)
        self.keys = (
            tenant_keys(getattr(args, "tenant_keys", None)) if keys is None else keys
        )
        self.single = getattr(args, "single_tenant", False)
        self.enable_thinking = getattr(args, "enable_thinking", False)
        if self.keys and self.single:
            raise ValueError("ambiguous cache scope")
        self.max_inflight = getattr(args, "max_inflight", 64)
        self.queue_timeout = getattr(args, "queue_timeout", 60.0)
        self.health_timeout = getattr(args, "health_timeout", 10.0)
        self.write_timeout = getattr(args, "write_timeout", 15.0)
        self.pending_chunks = getattr(args, "max_pending_chunks", 64)
        self.inflight = self.rejected = self.expired = 0
        self.disconnects = self.slow = self.io_timeouts = 0
        self.preparing = asyncio.Semaphore(8)
        self.failed = False
        self.driver = self.busy_since = self.native_job = self.spill = None
        self.waiting_for_pool = False
        self.queue = Queue(
            args.pages,
            args.width,
            args.chunk,
            getattr(args, "prefix_checkpoints", 0) if self.keys or self.single else 0,
        )
        if self.queue.prefix.capacity and (
            getattr(args, "dram_mib", 0) or getattr(args, "ssd_mib", 0)
        ):
            from qweninfer.cache.pool import PrefixPool

            self.queue.prefix.pool = PrefixPool.create(
                runtime, self.queue.counters, args
            )
        self.policy_id, self.queue.select = policy_snapshot(args.chunk, args.width)
        self.previous_policy = None
        self.wake = asyncio.Event()
        self.held = []
        self.updating = False
        self.last_update = None
        self.steps = 0
        self.trace = getattr(args, "trace", False)

    def reload(self):
        self.updating = True
        self.wake.set()

    def fail(self):
        if self.failed:
            return
        self.failed = True
        q = self.queue
        for r in (*q.active.values(), *q.pending, *self.held):
            if not r.cancelled:
                terminate(r, "error")
        q.pending.clear()
        self.held.clear()
        self.wake.set()
        # A thread in prepare()/execute() still borrows the slots, page table
        # and masks. Notify clients now, release those objects at the fence.
        jobs = [j for j in (self.native_job, self.spill) if j is not None]
        if any(not j.done() for j in jobs):
            asyncio.gather(*jobs, return_exceptions=True).add_done_callback(
                self.release_failed
            )
        else:
            self.release_failed()

    def release_failed(self, work=None):
        if work is not None and not work.cancelled():
            work.exception()
        self.native_job = self.spill = None
        for r in tuple(self.queue.active.values()):
            self.queue.release(r)
        self.queue.prefix.clear()

    async def drive(self):
        self.driver = asyncio.current_task()
        try:
            await self._drive()
        finally:
            # Wake every stream before aiohttp stops listening.
            self.fail()

    def deliver(self, step, ids, logits):
        # Do not retain the last client and its grammar in the idle driver frame.
        for r, tokens, reason in self.queue.commit(step, ids):
            text = r.stopper.text if r.stopper and reason != "error" else None
            try:
                r.replies.put_nowait((tokens, reason, logits, text))
            except asyncio.QueueFull:
                self.slow += 1
                r.cancelled = True
                if r.slot >= 0:
                    self.queue.release(r)
                terminate(r, "slow")

    async def wait_for_pool(self, future):
        self.busy_since = time.monotonic()
        self.waiting_for_pool = True
        try:
            return await asyncio.shield(future)
        finally:
            self.waiting_for_pool = False
            self.busy_since = None

    async def _drive(self):
        loop = asyncio.get_running_loop()
        pool = self.queue.prefix.pool
        backup = ()
        while not self.failed:
            if self.spill is not None and (
                self.spill.done() or not self.queue.stable_decode()
            ):
                if pool.backing:
                    pool.cancel_backup = True
                await self.wait_for_pool(self.spill)
                self.spill = None
                if self.failed:
                    return
            if backup:
                if self.spill is None and self.queue.stable_decode():
                    pool.backing = len(backup)
                    pool.cancel_backup = False
                    self.spill = loop.run_in_executor(None, pool.back_up, backup)
                backup = ()
            try:
                step = self.queue.schedule()
            except PolicyError as error:
                if self.previous_policy is None:
                    raise
                self.policy_id, self.queue.select = self.previous_policy
                self.previous_policy = None
                self.last_update = dict(ok=False, reason="runtime policy rollback")
                print("policy rollback", self.policy_id[:12], repr(error), flush=True)
                continue
            if pool is not None and self.spill is None and (pool.load or pool.retired):
                if not pool.load and pool.can_overlap(
                    step, self.queue.writable_pages()
                ):
                    self.queue.counters["kv_pool_overlap"] += 1
                    self.spill = loop.run_in_executor(None, pool.exchange)
                else:
                    if not pool.load:
                        self.queue.counters["kv_pool_serial"] += 1
                    self.native_job = loop.run_in_executor(None, pool.exchange)
                    loaded = await self.wait_for_pool(self.native_job)
                    self.native_job = None
                    if self.failed:
                        return
                    if pool.load:
                        self.queue.prefix.finish_promotion(loaded)
                    if step is None:
                        continue
            if step is not None:
                if self.trace:
                    start = time.monotonic_ns()
                    active = len(self.queue.active)
                    waiting = len(self.queue.pending)
                    prior = max(r.done for r in step.rows)
                    before = self.queue.counters["generation_tokens"]
                self.busy_since = time.monotonic()
                self.native_job = loop.run_in_executor(None, self.native.run, step)
                ids, logits = await asyncio.shield(self.native_job)
                self.native_job = None
                self.busy_since = None
                if self.failed:
                    return
                self.steps += 1
                self.deliver(step, ids, logits)
                if pool is not None and pool.dram.capacity and step.prefill:
                    backup = self.queue.backup_candidates(step.rows[0])
                if self.trace:
                    us = (time.monotonic_ns() - start) // 1000
                    emitted = self.queue.counters["generation_tokens"] - before
                    if not step.prefill:
                        offered = sum(step.lengths())
                        matches = sum(map(bool, step.proposals))
                        print(
                            f"shape,{self.steps},{len(step.rows)},{step.width},{step.source},"
                            f"{step.regular},{offered},{matches},{sum(map(len, ids))},{emitted},{us}",
                            flush=True,
                        )
                    print(
                        f"step,{self.steps},{int(step.prefill)},{step.width},{len(step.rows)},"
                        f"{active},{waiting},{prior},{emitted},{start},{us}",
                        flush=True,
                    )
                ids = logits = None
                continue
            if self.updating:
                start = time.monotonic()
                try:
                    policy_id, fn = policy_snapshot(self.args.chunk, self.args.width)
                except Exception as error:
                    print("policy rejected", repr(error), flush=True)
                    ok = False
                else:
                    # Even a failed probe of a replacement can write into the page pool.
                    await self.clear_cache()
                    if self.failed:
                        return
                    ok = await asyncio.to_thread(self.native.reload)
                    if ok and policy_id != self.policy_id:
                        self.previous_policy = self.policy_id, self.queue.select
                        self.policy_id, self.queue.select = policy_id, fn
                self.last_update = dict(ok=ok, seconds=time.monotonic() - start)
                self.queue.pending.extend(self.held)
                self.held.clear()
                self.updating = False
                continue
            self.wake.clear()
            await self.wake.wait()

    async def clear_cache(self):
        # Remove all visibility on the event loop. Large unmaps and anonymous
        # file truncation can take seconds and must not stall other endpoints.
        prefix = self.queue.prefix
        items = prefix.clear(defer_close=True)
        if items:
            await asyncio.to_thread(prefix.pool.close, items)

    async def reset_prefix_cache(self, req):
        if self.keys:
            return failure(
                403, "global cache reset is disabled in tenant mode", "forbidden"
            )
        q = self.queue
        if self.spill is not None and not (q.active or q.pending):
            await asyncio.shield(self.spill)
        if (
            self.native_job is not None
            or (self.spill is not None and not self.spill.done())
            or q.active
            or q.pending
            or self.held
            or self.updating
        ):
            return web.json_response({"error": "server busy"}, status=409)
        await self.clear_cache()
        return web.json_response({"ok": True})

    def unavailable(self):
        if self.failed or not self.driver or self.driver.done():
            return "driver_unavailable"
        since = self.busy_since
        if self.waiting_for_pool:
            # A long swap makes progress segment by segment. Background I/O
            # must never hide a stalled model step.
            since = max(since, self.queue.prefix.pool.progress)
        if since and time.monotonic() - since >= self.health_timeout:
            return "no_progress"
        return None

    async def live(self, req):
        alive = not self.failed and self.driver is not None and not self.driver.done()
        return web.json_response({"alive": alive}, status=200 if alive else 503)

    async def health(self, req):
        reason = self.unavailable()
        if not reason and self.updating:
            reason = "updating"
        if not reason and self.inflight >= self.max_inflight:
            reason = "overloaded"
        return web.json_response(
            dict(
                ready=not reason,
                reason=reason,
                busy_seconds=(
                    time.monotonic() - self.busy_since if self.busy_since else 0.0
                ),
                model=MODEL,
                revision=self.native.revision,
                policy=self.policy_id,
                steps=self.steps,
                updating=self.updating,
                last_update=self.last_update,
            ),
            status=503 if reason else 200,
        )

    async def models(self, req):
        return web.json_response(
            dict(
                object="list",
                data=[
                    dict(
                        id=MODEL,
                        object="model",
                        owned_by="local",
                        max_model_len=CONTEXT,
                    )
                ],
            )
        )

    async def metrics(self, req):
        sizes = "".join(
            f"engine:{key}_bytes_per_rank {value}\n"
            for key, value in getattr(self.native, "sizes", {}).items()
        )
        return web.Response(
            text=self.queue.metrics()
            + sizes
            + f"engine:inflight {self.inflight}\nengine:admission_rejected_total {self.rejected}\n"
            f"engine:queue_expired_total {self.expired}\nengine:held {len(self.held)}\n"
            f"engine:client_disconnects_total {self.disconnects}\n"
            f"engine:slow_clients_total {self.slow}\n"
            f"engine:io_timeouts_total {self.io_timeouts}\n",
            content_type="text/plain",
        )

    def remove_waiter(self, r):
        for pool in (self.queue.pending, self.held):
            try:
                pool.remove(r)
                return True
            except ValueError:
                pass
        return False

    def expire(self, r):
        if self.remove_waiter(r):
            self.expired += 1
            terminate(r, "timeout")

    async def generate(self, route, req):
        tenant = self.keys.get(req.headers.get("Authorization", ""))
        if self.keys and not tenant:
            return failure(401, "invalid tenant credentials", "unauthorized")
        if self.unavailable():
            return failure(503, "inference unavailable", "service_unavailable")
        if self.inflight >= self.max_inflight:
            self.rejected += 1
            return failure(429, "request capacity exceeded", "rate_limit_error")
        io = ClientIO(req, self.write_timeout)
        self.inflight += 1
        try:
            result = await self.request(req, tenant, io, route)
            if not result.prepared:
                await io.send(result.prepare(req))
            await io.send(result.write_eof())
            return result
        except (ConnectionError, asyncio.CancelledError):
            if io.timed_out:
                self.io_timeouts += 1
            elif not self.failed:
                self.disconnects += 1
            raise
        finally:
            io.close()
            self.inflight -= 1

    def prepare(self, body):
        schema = response_schema(body)
        # chat_options has already resolved top-level reasoning_effort. Use
        # the same effective flag for the template, tool policy and parser.
        options = body.get("chat_template_kwargs", {})
        if "messages" in body and "enable_thinking" not in options:
            options = dict(
                options,
                enable_thinking=self.enable_thinking or "reasoning_effort" in options,
            )
            body = dict(body, chat_template_kwargs=options)
        ids, media, policy = prepare_tools(self.front, body)
        compiled = None
        if schema is not None:
            if (
                policy
                or body.get("stop")
                or body.get("ignore_eos")
                or not body.get("skip_special_tokens", True)
                or body.get("logprobs")
            ):
                raise ValueError(
                    "JSON constraints conflict with tools, stop, ignore_eos, visible special tokens or logprobs"
                )
            compiled = self.compiler.prepare(schema)
        thinking = (
            policy.thinking
            if policy
            else (
                "messages" in body
                and body.get("add_generation_prompt", True)
                and options["enable_thinking"]
            )
        )
        return ids, media, policy, compiled, thinking

    async def bounded_work(self, fn, *args):
        # A cancelled handler cannot stop a running tokenizer/compiler thread.
        # Keep its permit until the actual job ends, including after disconnect.
        await self.preparing.acquire()
        try:
            work = asyncio.get_running_loop().run_in_executor(None, fn, *args)
        except BaseException:
            self.preparing.release()
            raise

        def done(future):
            self.preparing.release()
            if not future.cancelled():
                future.exception()

        work.add_done_callback(done)
        return await asyncio.shield(work)

    async def request(self, req, tenant, io, route):
        try:
            try:
                body = await asyncio.wait_for(req.json(), timeout=self.queue_timeout)
            except asyncio.TimeoutError:
                self.io_timeouts += 1
                timeout_response = failure(
                    408, "request body deadline exceeded", "request_timeout"
                )
                timeout_response.force_close()
                return timeout_response
            ignored = remove_unknown_fields(body)
            if ignored:
                await self.bounded_work(log_unsupported, req.path, ignored)
            stop, lp, sampling = validate(body, route, MODEL)
            body = chat_options(body)
            ids, media, policy, compiled, thinking = await self.bounded_work(
                self.prepare, body
            )
            if route == "/tokenize":
                check_ids(ids)
                return web.json_response(
                    dict(tokens=ids, count=len(ids), max_model_len=CONTEXT)
                )
            stream = body.get("stream", False)
            limit = body.get("max_completion_tokens")
            if limit is None:
                limit = body.get("max_tokens", min(1024, CONTEXT - len(ids)))
            decoder = TextStream(
                self.table, body.get("skip_special_tokens", True), stop
            )
            include = reasoning_mode(body)
            budget = body.get("thinking_token_budget")
            if budget == -1:
                budget = None
            chat = "messages" in body
            if (
                (budget is not None or body.get("reasoning_effort") is not None)
                and "enable_reasoning_parser" not in body
                and include is None
            ):
                include = True
            structured = None
            if compiled:
                # Keep content a single JSON value, even with legacy parsing disabled.
                include = (
                    chat
                    and include is not False
                    and body.get("enable_reasoning_parser", True)
                )
                structured = StructuredStream(
                    compiled, decoder, chat, include, thinking
                )
                parser = structured if chat else None
            elif policy:
                parser = ToolParser(policy, decoder, include=include)
            elif include is not None:
                parser = ReasoningParser(decoder, thinking, include)
            else:
                parser = None
            stopper = parser or structured or (decoder if stop else None)
            presence, frequency = (
                body.get("presence_penalty", 0),
                body.get("frequency_penalty", 0),
            )
            control = None
            if presence or frequency or budget is not None or structured:
                control = Controls(presence, frequency, budget, thinking, structured)
            r = Request(
                ids,
                limit,
                body.get("ignore_eos", False),
                lp,
                media,
                sampling=sampling,
                control=control,
                cache_salt=body.get("cache_salt"),
                namespace=(tenant, body.get("user")) if self.single or tenant else None,
                stopper=stopper,
            )
        except (
            TypeError,
            KeyError,
            ValueError,
            AttributeError,
            OSError,
            OverflowError,
            RecursionError,
            TemplateError,
        ) as exc:
            return failure(400, str(exc), "invalid_request_error")
        if self.unavailable():
            return failure(503, "inference unavailable", "service_unavailable")
        r.replies = asyncio.Queue(maxsize=self.pending_chunks)
        name = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        base = dict(
            id=name,
            model=MODEL,
            created=int(time.time()),
            object=("chat.completion.chunk" if stream else "chat.completion")
            if chat
            else "text_completion",
        )
        fragments, count = [], 0
        reasoning = [] if include and not stream else None
        response = None
        timeout = asyncio.get_running_loop().call_later(
            self.queue_timeout, self.expire, r
        )
        try:

            async def write(data):
                await io.send(response.write(data))

            (self.held if self.updating else self.queue.pending).append(r)
            self.wake.set()
            if stream:
                io.streaming()
                response = web.StreamResponse(
                    headers={
                        "Content-Type": "text/event-stream",
                        "Cache-Control": "no-cache",
                    }
                )
                await io.send(response.prepare(req))
                if parser:
                    await write(tool_delta(base, {"role": "assistant"}))
            while True:
                tokens, finish, logits, text = await r.replies.get()
                if structured and finish in ("stop", "length") and structured.complete:
                    # The slot is already released. Final schema validation must
                    # not hold the batch or emit a successful terminal event early.
                    if not await self.bounded_work(structured.valid):
                        self.queue.counters["output_errors"] += 1
                        finish = "error"
                if finish in ("error", "timeout", "slow"):
                    status, kind, message = {
                        "error": (500, "model_error", "inference failed"),
                        "timeout": (504, "queue_timeout", "queue deadline exceeded"),
                        "slow": (504, "slow_client", "response backlog exceeded"),
                    }[finish]
                    fault = {
                        "error": {
                            "message": message,
                            "type": kind,
                        }
                    }
                    if not stream:
                        return web.json_response(fault, status=status)
                    await write(
                        stream_data(
                            {
                                **base,
                                **fault,
                                "choices": [
                                    {
                                        "index": 0,
                                        **({"delta": {}} if chat else {"text": ""}),
                                        "finish_reason": "error",
                                    }
                                ],
                            }
                        )
                    )
                    await write(b"data: [DONE]\n\n")
                    return response
                count += len(tokens)
                if text is None:
                    text = decoder.decode(tokens, finish)
                if parser:
                    if finish == "invalid_tool_call":
                        fault = dict(message=text, type="invalid_tool_call")
                        if not stream:
                            return web.json_response({"error": fault}, status=502)
                        await write(tool_delta(base, {}, "error", error=fault))
                        await write(b"data: [DONE]\n\n")
                        return response
                    events = text
                    if stream:
                        for delta in events:
                            await write(tool_delta(base, delta))
                        if finish:
                            await write(tool_delta(base, {}, finish))
                    else:
                        for event in events:
                            if "content" in event:
                                fragments.append(event["content"])
                            elif reasoning is not None and "reasoning" in event:
                                reasoning.append(event["reasoning"])
                elif stream and (text or finish):
                    choice = dict(index=0, finish_reason=finish)
                    if chat:
                        choice["delta"] = dict(content=text)
                    else:
                        choice["text"] = text
                    await write(stream_data(dict(**base, choices=[choice])))
                elif not stream:
                    fragments.append(text)
                if finish:
                    break
            usage = dict(
                prompt_tokens=len(ids),
                prompt_tokens_details={"cached_tokens": r.cached},
                completion_tokens=count,
                total_tokens=len(ids) + count,
            )
            if control and chat and (budget is not None or structured):
                usage["completion_tokens_details"] = {
                    "reasoning_tokens": control.reason_tokens
                }
            if stream:
                if (body.get("stream_options") or {}).get("include_usage"):
                    await write(stream_data(dict(**base, choices=[], usage=usage)))
                await write(b"data: [DONE]\n\n")
                return response
            choice = dict(index=0, finish_reason=finish)
            if chat:
                content = "".join(fragments)
                choice["message"] = dict(role="assistant", content=content)
                if reasoning:
                    choice["message"].update(aliases("".join(reasoning)))
                if finish == "tool_calls":
                    choice["message"].update(
                        content=content if content.strip() else None,
                        tool_calls=parser.calls,
                    )
            else:
                choice["text"] = "".join(fragments)
            if lp:
                choice["logprobs"] = self.front.probabilities(logits, tokens[0], lp)
            return web.json_response(dict(**base, usage=usage, choices=[choice]))
        finally:
            timeout.cancel()
            r.cancelled = True
            if r.slot < 0:
                self.remove_waiter(r)
            self.wake.set()

    def app(self):
        app = web.Application(client_max_size=64 << 20)
        prefix = normalize_prefix(getattr(self.args, "api_prefix", ""))
        path = partial(api_path, prefix)

        def generation(route):
            # Bind the protocol identity once. Only logs need the external URL.
            return web.post(path(route), partial(self.generate, route))

        app.add_routes(
            [
                web.get(path("/health"), self.health),
                web.get(path("/live"), self.live),
                web.get(path("/v1/models"), self.models),
                web.get(path("/metrics"), self.metrics),
                web.post(path("/reset_prefix_cache"), self.reset_prefix_cache),
                generation("/tokenize"),
                generation("/v1/chat/completions"),
                generation("/v1/completions"),
            ]
        )
        return app


async def serve(args):
    t = time.monotonic()
    keys = tenant_keys(getattr(args, "tenant_keys", None))
    runtime = Runtime(args)
    try:
        await _serve(args, runtime, keys, t)
    finally:
        # Tokenizer setup can fail while the native worker is still starting.
        # A cancelled run_in_executor call can also outlive its Python task.
        await asyncio.get_running_loop().shutdown_default_executor()
        runtime.close()


async def _serve(args, runtime, keys, t):
    _, front = await asyncio.gather(
        asyncio.to_thread(runtime.start),
        asyncio.to_thread(Frontend, args.model, args.media_root),
    )
    service = Service(args, runtime, front, keys=keys)
    runner = web.AppRunner(
        service.app(), access_log=None, handler_cancellation=True, shutdown_timeout=5.0
    )
    await runner.setup()
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    loop.add_signal_handler(signal.SIGHUP, service.reload)
    # A rank can fail while another is stuck in a collective. The native
    # process then grants a short window for explicit errors before hard exit.
    failure_pipe = None
    if hasattr(runtime, "watch_failures"):
        rd, wr = os.pipe()
        os.set_blocking(wr, False)
        failure_pipe = (rd, wr)

        def fatal():
            loop.remove_reader(rd)
            service.fail()
            stop.set()

        loop.add_reader(rd, fatal)
        runtime.watch_failures(wr)
    task = asyncio.create_task(service.drive())
    stopping = asyncio.create_task(stop.wait())
    try:
        await web.TCPSite(runner, "127.0.0.1", args.port).start()
        print(
            f"NPU KV cache size: {args.pages * PAGE:,} tokens; PID {os.getpid()} ready at {time.monotonic() - t:.3f}s",
            flush=True,
        )
        await asyncio.wait([task, stopping], return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            task.result()
        if service.failed:
            raise RuntimeError("native worker failed")
    finally:
        service.fail()
        try:
            await runner.cleanup()
        finally:
            stopping.cancel()
            task.cancel()
            await asyncio.gather(task, stopping, return_exceptions=True)
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                loop.remove_signal_handler(sig)
            if failure_pipe:
                runtime.watch_failures(-1)
                loop.remove_reader(rd)
                os.close(rd)
                os.close(wr)
