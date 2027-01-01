"""Real SDK round trip, without an intervening user prompt after tool responses."""
import json
import openai
from urllib.request import Request, urlopen

if __package__:
    from .endpoints import endpoint
    from .live_tools import WEATHER, CLOCK, named
else:
    from endpoints import endpoint
    from live_tools import WEATHER, CLOCK, named

base="http://127.0.0.1:19094"
def metrics():
    with urlopen(base + endpoint("/metrics")) as resp:
        return {k:float(v) for k,v in (line.split() for line in resp.read().decode().splitlines()
               if line.startswith(("vllm:spec_decode_num_", "engine:replayed_positions")))}

def run():
    sdk=openai.OpenAI(api_key="local-probe",base_url=base + endpoint("/v1"),timeout=120,max_retries=0)
    cases=[]
    failures=[]
    keys=set()
    a=metrics()
    for index,(stream,lang) in enumerate([(False,"en"),(True,"en"),(True,"zh"),(False,"zh")]):
        user=("Call get_weather for Paris and Tokyo in parallel, in this order. "
              "After receiving both tool results, reply ONLY with the two returned codes in this order, separated by a space."
              if lang=="en" else
              "请并行调用两次 get_weather，先查 Paris 再查 Tokyo，city 请使用我给的英文名称。收到工具结果后，只需依次输出两地的代号，用空格分隔。")
        msgs=[{"role":"user","content":user}]
        opts=dict(model="qwen3.6",tools=[WEATHER,CLOCK],parallel_tool_calls=True,temperature=0,max_tokens=256)
        codes={"Paris":f"STAR{index+45}X","Tokyo":f"BOX{index+37}Y"}
        row=dict(case=index,stream=stream,lang=lang)
        try:
            # Reuse the returned SDK object directly, including string arguments
            # and nullable assistant content.
            reply=sdk.chat.completions.create(messages=msgs,tool_choice="required",**opts)
            choice=reply.choices[0]
            calls=choice.message.tool_calls
            assert choice.finish_reason=="tool_calls" and len(calls)==2
            msgs.append(choice.message)
            results={}
            for call in calls:
                assert call.function.name=="get_weather" and call.id and call.id not in keys
                keys.add(call.id)
                city=json.loads(call.function.arguments)["city"]
                assert city in codes and city not in results
                results[city]={"role":"tool","tool_call_id":call.id,"content":codes[city]}
            msgs.extend([results["Tokyo"],results["Paris"]])
            if stream:
                with sdk.chat.completions.stream(messages=msgs,tool_choice="auto",**opts) as wire:
                    msg=wire.get_final_completion().choices[0]
            else:
                msg=sdk.chat.completions.create(messages=msgs,tool_choice="auto",**opts).choices[0]
            text=msg.message.content or ""
            row.update(finish=msg.finish_reason,text=text[:100],expected=" ".join(codes.values()))
            assert msg.finish_reason=="stop" and not msg.message.tool_calls
            assert codes["Paris"] in text and codes["Tokyo"] in text
            assert text.index(codes["Paris"])<text.index(codes["Tokyo"])
            row["ok"]=True
        except Exception as e:
            failures.append(index)
            row.update(ok=False,error=repr(e)[:250])
        print(json.dumps(row,ensure_ascii=False),flush=True)
        cases.append(row)
    b=metrics()
    print(json.dumps(dict(summary=True,ok=not failures,cases=len(cases),failed=failures,deltas={k:v-a[k] for k,v in b.items()})))
    sdk.close()
    return int(bool(failures))

if __name__=="__main__":
    raise SystemExit(run())
