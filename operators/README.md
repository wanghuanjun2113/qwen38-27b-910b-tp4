# 910B4 算子

框架直接加载 38 个 Triton Ascend 入口和 12 个原生入口。前者按不同形状生成 90 个目标文件，后者由 11 个共享库提供。14 个外部 ACLNN 接口由匹配的 CANN 和 FLA NPU 环境提供。

| 目录 | 作用 |
|---|---|
| [triton](triton/) | 向量核、视觉处理、投机接受和离线特化清单 |
| [ascendc](ascendc/) | 注意力、线性递推与回放、归约通信及门控 |
| [catlass](catlass/) | INT8 矩阵乘、词表投影及相关头文件 |
| [build](build/) | 源码编译、打包和安装器代码 |
| [LICENSES](LICENSES/) | 许可证与依赖声明 |

## 一键生成离线包

从仓库根目录执行。默认使用已验证的 ABI 57 预编译产物，使用 Bash、Python 3 和 Git 即可，无需 NPU 或 Docker。完整克隆可以直接读取固定提交中的产物，浅克隆缺少该提交时需要仓库读取权限。离线机器也可以将 `QWENINFER_ARCHIVE` 指向已下载的 ABI 57 归档。

```bash
./build_ops.sh
cd dist
pkg=qweninfer-ops-910b4-aarch64.run
sha256sum -c "$pkg.sha256"
bash "$pkg" --check
bash "$pkg" --list
```

macOS 可用 `shasum -a 256 -c "$pkg.sha256"`。包内仅含算子、索引、许可与校验信息。外部校验文件和包应来自可信来源。默认输出路径可以通过 `./build_ops.sh --output /data/build/my-ops.run` 覆盖。

## 源码编译

修改了算子源码时，在 Linux ARM64 Docker 宿主机使用下列方式。需要驱动、[固定镜像](../docker/IMAGE) 和匹配的 CATLASS 头文件，构建容器不映射 NPU。编译器会检查 CATLASS 4de8fe570a 对应的 include 目录摘要。

```bash
export CATLASS_ROOT=/data/catlass
./build_ops.sh --from-source
```

如需保留编译目录，先在新目录编译，再打包。包中的库和目标文件全部来自所指定的目录。缺少文件或与构建时的校验清单不符会中止。

```bash
bash operators/build.sh out/ops
./build_ops.sh --compiled out/ops
```

## 独立安装

将生成的 `.run` 与 `.sha256` 一同带到目标机器，在匹配的 Linux ARM64、CANN 9.3.0.P253 容器里验证外部摘要后执行。安装需要 Python 3、ldd 和 nm。前缀应为可写绝对路径。

```bash
bash qweninfer-ops-910b4-aarch64.run --install-path /opt/qweninfer
bash qweninfer-ops-910b4-aarch64.run --verify --install-path /opt/qweninfer
```

也可以在已挂载整个仓库且包含默认产物的容器中运行 `bash operators/install.sh --install-path /opt/qweninfer`。文件位于安装前缀下的 `ops/lib/`、`ops/obj/` 和 `ops/operators.json`。重复安装只校验已有内容，遇到冲突请使用新的前缀。安装器不会向系统 OPP 注册算子。完整框架部署见[项目首页](../README.md)。
