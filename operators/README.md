# Qwen3.8-27B C17 自定义算子离线包

[单文件安装包](qwen38-c17-ops-910b4-aarch64.run) · [SHA256](qwen38-c17-ops-910b4-aarch64.run.sha256) · [算子清单](C17-operators.csv) · [验证记录](VALIDATION.md)

适用 Ascend 910B4、Linux ARM64、CANN 9.3.0.P253、C17 ABI 57。包内有 38 个 Triton Ascend 入口的 90 个 AOT 目标文件和索引、12 个 Ascend C / CATLASS 入口的 11 个动态库，以及许可、声明和清单。运行时调用的 14 个外部算子接口由匹配镜像里的 CANN 和 FLA NPU 提供。没有权重、分片、驱动或推理框架主体。

C17 通过 [Ops::load](https://github.com/wanghuanjun2113/qwen38-27b-910b-tp4/blob/cddcc73defeb0c36fbdbc6bd2e9e7964fee02b4d/candidates/17_guarded_state/native/device.hpp#L171) 读取索引和向量核，通过 [Runtime.start](https://github.com/wanghuanjun2113/qwen38-27b-910b-tp4/blob/cddcc73defeb0c36fbdbc6bd2e9e7964fee02b4d/candidates/17_guarded_state/engine/native.py#L166) 和原生执行器加载共享库。安装器沿用这条链路，保留系统 OPP 目录及环境变量。CANN 标准 `custom_opp` 包采用 vendors 目录及配套注册机制，部署方法见[昇腾算子包部署说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0069.html)。本包不能直接给其他框架新增 ACLNN 或 torch_npu 接口。

**现有 C17 全量安装已带相同算子，无须再装。** 此包用于单独交付、离线核验和用相同版本源码装配一套新实例。安装操作不会占用 NPU，不覆盖已有版本。仅安装算子不会自动改变任何服务的加载路径。

## 从仓库根目录安装

若希望直接启动服务，宿主机设置 `export C17_DATA=/data/q38-c17`，执行 `bash operators/install.sh`。它会将算子与仓库里的 ABI 57 框架组装到同一数据目录。启动时执行 `bash release/docker-run.sh start`。完整命令和版本约束见[根目录说明](../README.md#c17-算子包)。

## 在容器内安装

把包和校验文件一起放到容器可读目录，例如只读挂载至 `/pkg`。在 C17 固定镜像内执行以下命令。目标路径需为可写的绝对路径，普通用户可选自己的数据目录。需要 Python 3、ldd 和 nm。

```bash
cd /pkg
pkg=qwen38-c17-ops-910b4-aarch64.run
sha256sum -c "$pkg.sha256"
bash "$pkg" --check
bash "$pkg" --install-path=/opt/q38-c17
bash "$pkg" --verify --install-path=/opt/q38-c17
```

- `--check` 校验内嵌内容，`--list` 输出 50 个入口，二者都不安装文件。下载后请先与可信来源的整包 SHA256 比对。校验值不等同于发行签名。
- `--install-path` 会生成 `<目录>/ops/lib`、`ops/obj`、`ops/operators.json` 及校验清单。`--verify` 逐文件检查内容、模式、运行库依赖和 12 个原生导出符号。具体加载效果仍要用实际推理检查。
- 重复执行会校验原目录。遇到不匹配版本、文件损坏、链接或额外文件时停止。升级和回退用不同的独立目录，不在运行中的实例内换库。

## 与 C17 组装

需要本仓库的 [C17 源码](../candidates/17_guarded_state/) 及其 `build/core.so`、`plan.so` 和 `resize.so`。容器内挂载仓库根目录到 `/repo`，算子包目录到 `/pkg`。在上面的单独安装之后或直接从新目录开始都可以。

```bash
export C17_HOME=/opt/q38-c17
bash /pkg/qwen38-c17-ops-910b4-aarch64.run --install-path="$C17_HOME" --with-c17=/repo
bash /pkg/qwen38-c17-ops-910b4-aarch64.run --verify --install-path="$C17_HOME"
```

这会额外生成标准 `$C17_HOME/app`。安装器从内嵌算子取 11 个库和 90 个目标文件，从仓库读取其余已锁定版本的文件，逐项校验后装配。不会加载仓库自带的 11 个算子库，也不依赖原始运行时压缩包来组装。修改源码后需重新构建匹配版本。

宿主机使用 Docker 时，可从本包所在目录执行以下完整示例。把 REPO 换成已检出的仓库根目录。数据目录需与现有实例隔离，启动脚本默认使用物理卡 4–7 和 CPU 0–127。

```bash
set -eu
export REPO=/data/qwen38-27b-910b-tp4
export C17_DATA=/data/q38-c17-from-ops
export WEIGHTS_ROOT=/home/models
pkg=qwen38-c17-ops-910b4-aarch64.run
sha256sum -c "$pkg.sha256"
mkdir -p "$C17_DATA"
image=$(cat "$REPO/release/IMAGE")
docker run --rm --network none --entrypoint /bin/bash \
  -v "$PWD:/pkg:ro" -v "$REPO:/repo:ro" \
  -v "$C17_DATA:/opt/q38-c17" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  "$image" "/pkg/$pkg" --install-path=/opt/q38-c17 --with-c17=/repo
bash "$REPO/release/docker-run.sh" start
```

默认匿名模式下不跨请求复用前缀。首次启动时输入真实动态 INT8 权重目录，切片后路径会保存。另一个终端可用 `curl -fsS http://127.0.0.1:19094/health` 检查就绪。原服务端口、租户隔离和启动边界见 [C17 安装说明](https://github.com/wanghuanjun2113/qwen38-27b-910b-tp4/blob/cddcc73defeb0c36fbdbc6bd2e9e7964fee02b4d/release/README.md)。

## 从源码编译并打包

在 Linux ARM64 宿主机上，从仓库根目录执行。前置步骤见[获取指定版本的 CATLASS 头文件](../README.md#2-从源码编译算子)。`CATLASS_ROOT` 指向宿主机的 CATLASS 源码根目录。使用一个新的输出目录。

```bash
export CATLASS_ROOT="$PWD/out/catlass"
pkg=qwen38-c17-ops-910b4-aarch64.run
bash operators/build/compile.sh out/c17-ops
python3 operators/build/build.py --compiled out/c17-ops \
  release/qwen38-910b4-tp4-17_guarded_state.tar.gz "out/$pkg"
cmp "operators/$pkg" "out/$pkg"
export C17_DATA=/data/q38-c17-rebuilt
bash operators/install.sh "out/$pkg"
```

[compile.sh](build/compile.sh) 在临时容器中分别执行 Bisheng 和 Triton 编译。输出目录中的 `SOURCES.sha256` 对应仓库的 `candidates/17_guarded_state`，`BINARIES.sha256` 对应输出目录本身。可从仓库根目录进行复核。

```bash
(cd candidates/17_guarded_state && sha256sum -c --quiet ../../out/c17-ops/SOURCES.sha256)
(cd out/c17-ops && sha256sum -c --quiet BINARIES.sha256)
```

传入 `--compiled` 后，打包器从编译输出读取全部 `lib/*.so`、`obj/*.o` 和 `obj/index`。它用仓库中固定的 C17 归档验证每一项摘要并取得许可和装配元数据。缺失的编译产物不会由原包补齐。此流程复建当前 C17，若改动算法并改变二进制摘要，需为新版本建立新的清单和验证记录。

## 从发布归档重新打包

使用随附的 [build.py](build/build.py) 和 [installer.py](build/installer.py)，从原始 C17 运行时包中按白名单抽取预编译产物。无需重新编译内核。构建器只接受摘要匹配的 ABI 57 版本。在本仓库的 `operators/` 目录内执行以下命令。

```bash
REPO=$(cd .. && pwd -P)
mkdir -p "$REPO/out/repacked"
python3 build/build.py "$REPO/release/qwen38-910b4-tp4-17_guarded_state.tar.gz" \
  "$REPO/out/repacked/qwen38-c17-ops-910b4-aarch64.run"
cmp qwen38-c17-ops-910b4-aarch64.run "$REPO/out/repacked/qwen38-c17-ops-910b4-aarch64.run"
```
