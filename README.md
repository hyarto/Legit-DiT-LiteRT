# Legit-DiT → LiteRT

把 [heyanzhuo/Legit-DiT](https://huggingface.co/heyanzhuo/Legit-DiT) 的 **CFG 8 蒸馏学生模型**(original 与 mask-refine 两套)以及对应的 **FLUX.2 VAE** 转成 LiteRT (`.tflite`),并且尽可能保证 **GPU delegate 可以整图 offload**。

| 产物 | 说明 | 大小 |
|---|---|---|
| `legit-dit-original-cfg8.tflite` | original CFG 8,单步速度场 | 243 MB |
| `legit-dit-maskrefine-cfg8.tflite` | mask-refine CFG 8,单步速度场 | 243 MB |
| `legit-vae-decoder.tflite` | 归一化 latent → RGB | 200 MB |
| `legit-vae-encoder.tflite` | RGB → 归一化 latent(img2img 用) | 139 MB |
| `attributes.json`, `manifest.json` | 属性词表、I/O 规格、采样说明 | |

转换好的模型在 GitHub Releases(prerelease)里。

![reference / original / mask / mask-refine+pose](docs/compare.png)
*官方 cfg8 样图 · 本项目 tflite(original) · 羽化 pose mask · tflite(mask-refine)+mask,seed 42,8 步*

## 为了 GPU offload 做了什么

GPU delegate 对 rank>4 张量、int64、gather、fp16 下的大数值都很敏感,所以不是直接 `litert_torch.convert(原模型)`,而是重写成**数学等价**的 GPU 友好版本(`legit_litert/dit.py`, `vae.py`, `ops.py`):

* **属性 embedding 折叠成常量表**:`E[id] + semantic_basis[id]@W` 再过 `local_projection`,全是对 one-hot 的线性映射,转换时预计算。图的输入是 float one-hot,没有 int64 / gather。
* **时间特征放到 host 算**:`cos/sin(1000·t·freq)` 的参数可达 1000 rad,fp16 的 GPU kernel 表示不了。输入是 256 维 `time_feat` / `step_feat`。
* **2D RoPE 改成 split-half 形式**:对 q/k 投影的行(及 q/k RMSNorm 权重)做逐头偶/奇重排,图里没有 `unflatten/unbind/stack` 产生的 5D 张量;`1/√d` 并入 q 的 RoPE 表。
* adaLN 的 `+1`、上采样 skip 的 `√0.5`、VAE 注意力的 `1/√C` 都并入权重。
* ConvNeXt 块全程 NCHW + 1×1 conv + 通道轴 LayerNorm,没有 `movedim`。QKV / MLP 拆成独立 Linear,避免 chunk。
* **VAE GroupNorm** 用 `MEAN + 1×1 conv(组平均) + SUB/MUL/RSQRT` 实现(无 5D reshape);平方前先把中心化输入缩小 8 倍——真实 VAE 里 GroupNorm 输入峰值 ~350,`350² > 65504` 会在 fp16 下溢出成 NaN(这是用 CPU fp16 模拟时实际抓到的 bug)。
* VAE 的 BatchNorm 反/归一化 + `pixel_(un)shuffle` 折叠成 `(1,32,H,W)` 常量的逐像素仿射。
* 输入输出为 **NHWC**。

`python -m legit_litert.audit *.tflite` 静态检查:算子是否都在 GPU delegate 支持集合内、是否有 rank>4 / int64 / 动态 shape。

### 验证结果(真实权重)

| 对比 | 最大绝对误差 |
|---|---|
| GPU 友好 PyTorch vs 原版 PyTorch(DiT,有/无 pose) | ≤ 1.2e-5 |
| tflite(CPU) vs 原版 PyTorch(DiT,两个 variant) | ≤ 8e-6 |
| VAE decoder tflite vs diffusers | 5e-6 |
| VAE encoder tflite vs diffusers | 1e-5 |
| fp16 模拟(CPU) DiT 输出 | 5.8e-3(输出均值幅度 0.9) |
| fp16 模拟(CPU) VAE decoder | 2.9e-3(像素范围 [-1,1],8bit 1 LSB = 7.8e-3) |
| DiT 全部 conv/linear 输出的 fp32 峰值 | 14.3(fp16 上限 65504) |

审计:DiT ×2、VAE decoder / encoder 均 **无需检查的算子、无 rank>4 张量、无 int64、无动态 shape**。

> ⚠️ **诚实声明**:转换环境(沙箱)没有 GPU,所以**没有在真实 GPU delegate 上跑过**。"可 offload" 的依据是静态审计 + CPU fp16 模拟。上机后若有 partition 被拆开,先看 `audit` 的 histogram;精确 erf-GELU 若不被你的 delegate 支持,可用 `--gelu-approx`(tanh 近似,有轻微数值差异)。

## 模型接口

DiT(`serving_default`,全部 float32):

| 输入 | 形状 | 说明 |
|---|---|---|
| `x` | 1×36×24×32 | 当前 latent(NHWC) |
| `time_feat` | 1×256 | `ops.time_features(t)` |
| `step_feat` | 1×256 | `ops.time_features(dt)`,`dt = t_i − t_{i+1}` |
| `global_onehot` | 1×2×9 | 属性 one-hot(见下) |
| `local_onehot` | 1×18×97 | 同上 |
| `pose_mask` | 1×144×96×1 | 灰度剪影 [0,1];没有 mask 就全 0 |
| `pose_present` | 1 | 有 mask 为 1,否则 0 |

输出 `velocity`(1×36×24×32)。CFG 3.0 / pose guidance 1.5 已烘焙进权重,**每步只前向一次**:`x ← x − dt · velocity`。

采样:8 步,`t = 3u/(1+2u)`,`u = linspace(1,0,9)`,初始 `x ~ N(0,I)`。最后 `vae_decoder(x)` → [-1,1] RGB,`(img+1)·127.5`。

属性编码(与原仓库一致):`attributes.json` 里字段按字母序,值编号从 1 开始,0 = 未设置;one-hot 的第 i 行在 `id_i` 处为 1,其余补 0 到 `pad`(global 9,local 97)。参考实现:`legit_litert/attributes.py`,完整采样流程:`scripts/sample.py`。

## 复现

```bash
pip install -r requirements.txt
python -m legit_litert.fetch --dest Legit-DiT          # 下载权重 + 原版代码(仅对照用)
python scripts/convert.py --source Legit-DiT --out dist
python scripts/verify.py  --source Legit-DiT --out dist --fp16-sim
python -m legit_litert.audit dist/*.tflite
python scripts/sample.py --dist dist --variant original \
    --attributes Legit-DiT/condition.example.json --seed 42 --output out.png
```

转换在 2 核 / 2 GB 内存的机器上约 1 分钟(DiT 每个 ~18 s)。资源更小的机器可以先用同架构的小配置验证脚本:

```bash
python scripts/convert.py --tiny --source Legit-DiT --out dist-tiny --fp16-weights
python scripts/verify.py  --tiny --source Legit-DiT --out dist-tiny
pytest tests -q
```

其他选项:`--fp16-weights`(额外产出仅权重 fp16 的 `*.fp16.tflite`,体积减半)、`--parts`、`--variants`、`--lightweight`(降低转换内存)。

## Web demo(浏览器内推理,可直接部署到 Vercel)

`web/` 是一个纯前端 demo(Vite + React + Tailwind + [LiteRT.js](https://ai.google.dev/edge/litert/web)),在浏览器里完整跑 8 步采样 + VAE 解码,**有 WebGPU 就用 WebGPU**,否则自动退到 Wasm(CPU)。
权重不进仓库,运行时从本仓库的 GitHub pre-release(`v0.1.0-pre`)拉取,并按 `manifest.json` 里的 sha256 校验、写入 Cache Storage(同一份权重只下载一次;替换 release 里的权重后 sha 变化,会自动重新下载)。

* 两个 variant(original / mask-refine,后者可在画布上画姿态剪影),全部属性下拉框,seed,历史,PNG 下载
* 低内存模式(默认在 `deviceMemory < 8` 时开启):同一时刻只驻留一个模型
* GPU 精度 fp16 / fp32;fp16 产生 NaN 时提示并切到 fp32

### 部署到 Vercel

[![Deploy](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https://github.com/hyarto/Legit-DiT-LiteRT)

导入仓库即可,**不需要任何设置**(根目录的 `vercel.json` 已指定 `web/` 的安装/构建/输出目录)。

GitHub release 下载地址会 302 到没有 CORS 头的存储域名,浏览器不能直接 `fetch`,所以 `api/asset.js`(Vercel Edge Function)在服务端跟随重定向并**流式**转发(白名单文件名,支持 Range)。可选环境变量:`GH_REPO`(默认 `hyarto/Legit-DiT-LiteRT`)、`GH_RELEASE_TAG`(默认 `v0.1.0-pre`)。

本地运行:

```bash
cd web && npm install && npm run dev
# 开发服务器没有 /api/asset,可指向任何带 CORS 的目录/服务:
#   http://localhost:5173/?assets=http://localhost:8000/      (目录里放 *.tflite + manifest.json + attributes.json)
# 或者用 `npx vercel dev`(仓库根目录)同时跑前端和 edge function
```

### 浏览器端验证

用 `web/scripts/serve-local.mjs`(模拟 `/api/asset`,权重来自 pre-release)+ `web/scripts/browser-test.mjs`(无头 Chromium,SwiftShader 软件 WebGPU),固定 seed 42、固定属性,走应用里真实的 `Pipeline.generate`(8 步 + VAE 解码):

| 后端 | 模型 | DiT | VAE | latent[0:8] 与 Wasm 差 | 图像均值/方差 |
|---|---|---|---|---|---|
| Wasm | original | XNNPACK | XNNPACK | – | 112.3761 / 62.2777 |
| **WebGPU fp32** | original | `fully accelerated` | `fully accelerated` | ≤ 1e-6 | 112.3762 / 62.2776 |
| Wasm | mask-refine + 姿态 mask | XNNPACK | XNNPACK | – | 118.8099 / 47.6054 |
| **WebGPU fp32** | mask-refine + 姿态 mask | `fully accelerated` | `fully accelerated` | ≤ 1e-6 | 118.8100 / 47.6054 |

```bash
cd web && npm ci && npm run build
ASSET_DIR=/path/to/release-files node scripts/serve-local.mjs &      # http://localhost:4173
PW_DIR=/path/with/playwright-core node scripts/browser-test.mjs --backend webgpu --precision fp32 --variant maskrefine --mask
```

> 软件 WebGPU 很慢(DiT ≈ 12 s/步,VAE ≈ 3 min,且约需 4–5 GB 内存+swap);真机 GPU 上是显存而不是主机内存。**fp16 没法在软件 WebGPU 上验证**(SwiftShader 没有 `shader-f16`),真机上若 fp16 出问题,界面会自动提示并切到 fp32。
>
> ⚠️ 已知坑:适配器**没有** `shader-f16` 时,LiteRT.js 的 `precision: "fp16"` 仍会生成含 `f16` 类型的 WGSL → 着色器编译失败,但**不抛异常**,模型静默输出全零(最终是一张纯灰图)。demo 现在在这种适配器上强制 fp32,并对 WebGPU 输出做"常量输出"检查,不会再静默出垃圾图。

## 范围

只转换 **mask-refine CFG 8**、**original CFG 8** 和 VAE。teacher / cfg4 不在范围内;转换器直接从 checkpoint 张量形状推断结构,同结构的其他学生权重理论上可直接用。

## License

脚本:Apache-2.0。模型权重沿用上游许可(Legit-DiT;VAE 来自 FLUX.2 klein 4B,Apache-2.0)。
