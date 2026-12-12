# Legit-DiT → LiteRT

把 [heyanzhuo/Legit-DiT](https://huggingface.co/heyanzhuo/Legit-DiT) 的 **CFG 8 蒸馏学生模型**(original 与 mask-refine 两套)以及对应的 **FLUX.2 VAE** 转成 LiteRT (`.tflite`),并且尽可能保证 **GPU delegate 可以整图 offload**。

| 产物 | 说明 | 大小 |
|---|---|---|
| `legit-dit-original-cfg8.tflite` | original CFG 8,单步速度场 | 243 MB |
| `legit-dit-maskrefine-cfg8.tflite` | mask-refine **Aspen 8**(Willow/Aspen,HF `01f8e50d`),单步速度场 | 319 MB |
| `legit-vae-decoder.tflite` | 归一化 latent → RGB | 200 MB |
| `legit-vae-encoder.tflite` | RGB → 归一化 latent(img2img 用) | 139 MB |
| `legit-taef2-decoder.tflite` | **TAEF2 解码器(蒸馏版)**:[madebyollin/taef2](https://huggingface.co/madebyollin/taef2) 的解码器在 Legit-DiT 自己的数据上微调([`taef2-distill.safetensors`](https://huggingface.co/heyanzhuo/Legit-DiT/blob/main/taef2-distill.safetensors)),归一化 latent → RGB,web demo 默认使用 | 5.7 MB |
| `legit-taef2-encoder.tflite` | TAEF2 编码器(蒸馏只改了解码器,编码器权重与原版逐位相同) | 5.7 MB |
| `legit-dit-original-cfg4.tflite` | original **CFG 4 蒸馏学生(4 步)**,feed 模式的预览模型;也支持 8 步 | 243 MB |
| `realesr-general-x4v3-t128-fp16.tflite` | Real-ESRGAN x4v3(**web demo 已不再使用**:无尽流最后的超分阶段已在所有模式下移除,文件仅保留在 release 里) | 2.5 MB |
| `attributes.json`, `manifest.json` | 属性词表、I/O 规格、采样说明 | |

转换好的模型在 GitHub Releases(prerelease)里。

![reference / original / mask / mask-refine+pose](docs/compare.png)
*官方 cfg8 样图 · 本项目 tflite(original) · 羽化 pose mask · tflite(mask-refine)+mask,seed 42,8 步*

## Mask Refine 更新:Willow / Aspen(HF `01f8e50d`)

HF 的 `mask-refine/` 换成了 Willow(teacher,24 步)+ **Aspen**(61.1M 稠密学生,EMA 权重)。本项目转换的是 Aspen:`mask-refine/cfg8.safetensors`(Aspen 8,step 6400)和 `mask-refine/cfg4.safetensors`(Aspen 4,step 4800),并已替换 pre-release `v0.1.0-pre` 里的
`legit-dit-maskrefine-cfg8.tflite`、`legit-dit-maskrefine-cfg4.tflite`、`legit-dit-maskrefine-cfg4-b2.tflite`、`legit-dit-maskrefine-cfg4-b4.tflite`,以及 `attributes-maskrefine.json` 和 `manifest.json`。

* **词表扩大了(旧词表的超集)**:`garment_description` 465 → 1742(one-hot 表 `[1,20,1742]`),`style` +`sweet / sweet_preppy / sweet_retro`,`garment_color` +`olive / teal / yellow`,`garment_pattern` +`stripe`,`hosiery_color` +`blue / yellow`,`hosiery_material` +`acrylic / silk`,`hosiery_type` +`toeless`,`shoe_presence` +`absent`。转换脚本不用改,one-hot 尺寸由 checkpoint 推断并与新词表核对一致(global `[12,22]`)。因为 embedding 表变大,文件从 260 MB 变为 319 MB。
* **web 不需要改接口**:one-hot 尺寸、词表文件名都来自 manifest;`maskfeed.ts` 补了新颜色同义词、`stripe` 图案和 `sweet*` 风格的映射;`onehot()` 现在在“词表比模型表大”时直接报错(而不是静默点亮错位的槽),提示刷新页面取匹配的词表。
* **验证**(CPU LiteRT vs PyTorch,`docs/verify_report_maskrefine.json` / `verify_report_maskrefine-cfg4.json`):max abs ≤ 1.1e-5,无 rank>4 张量;batch 版 b2 / b4 与 b1 **逐位一致**(误差 0.0,槽位互换仍独立,`docs/verify_report_batch_maskrefine.json`);release 上的文件已按 manifest 的 sha256 回读校验。
* **端到端**(官方示例的属性 + 羽化 mask,seed 42,TAEF2 解码):下图依次为 mask · 官方 Willow 24 步 · 官方 Aspen 8 · **本项目 cfg8** · 官方 Aspen 4 · **本项目 cfg4**。官方图由 CUDA 的随机数生成,噪声不同,所以只比较语义(牛仔迷你裙 / 白袜 / 白运动鞋),不比像素。

![mask · Willow 24 · Aspen 8 · ours cfg8 · Aspen 4 · ours cfg4](docs/maskrefine-willow-aspen-compare.png)

重新转换并替换 release(令牌只放环境变量):

```bash
python -c "from pathlib import Path; from legit_litert import fetch as f; [f.download(r, Path('Legit-DiT'), force=True) for r in (*f.SMALL, 'mask-refine/cfg8.safetensors', 'mask-refine/cfg4.safetensors')]"
python scripts/convert.py --source Legit-DiT --out dist --parts dit --variants maskrefine maskrefine-cfg4 --no-download --merge-manifest     # 先把 release 的 manifest.json 放进 dist/
python scripts/convert.py --source Legit-DiT --out dist --parts dit --variants maskrefine-cfg4 --batch 2 4 --no-download --merge-manifest
python scripts/verify.py --source Legit-DiT --out dist --variants maskrefine maskrefine-cfg4 --dit-only
python scripts/add_memory_to_manifest.py --manifest dist/manifest.json dist/legit-dit-maskrefine-*.tflite     # 重新转换会清掉 act_peak_bytes
GH_TOKEN=... python scripts/release_replace.py dist/legit-dit-maskrefine-*.tflite dist/attributes-maskrefine.json dist/manifest.json   # 权重在前,manifest 最后
```

## Aspen 更新(HF `04750d6f`,Willow / Aspen EMA 再更新)

HF 的 `mask-refine/` 在 `04750d6f`(“Update Willow and Aspen EMA and compare all four continued models”)里又换了权重(`mask-refine/cfg8.safetensors` step 6400 → sha256 `007f55e5…`,`mask-refine/cfg4.safetensors` step 4800 → `ab73e55f…`,与 `mask-refine/manifest.json` 一致),架构 / 配置 / 词表不变(`attributes-maskrefine.json` 与 release 上的逐字节相同,所以网页不用改)。已重新转换并替换 pre-release `v0.1.0-pre` 里的 `legit-dit-maskrefine-cfg8.tflite`、`-cfg4.tflite`、`-cfg4-b2.tflite`、`-cfg4-b4.tflite`,以及 `verify_report_maskrefine.json`、`verify_report_maskrefine-cfg4.json`、`verify_report_batch_maskrefine.json`、`fp16_sim_aspen.json`(新增)和 `manifest.json`(`models.aspen` 里记录 `hf_revision` 与源 checkpoint 的 sha256)。网页按 sha256 缓存权重,用户下次打开会自动取新文件。

| 对比(新权重) | 结果 |
|---|---|
| tflite(CPU) vs 原版 PyTorch,cfg8 / cfg4,有 / 无 pose(`docs/verify_report_maskrefine*.json`) | max abs ≤ 1.1e-5 |
| **fp16 模拟 DiT 输出 vs fp32**(`docs/fp16_sim_aspen.json`) | rel L2 0.126%(cfg8)/ 0.127%(cfg4),max abs 7.1e-3 / 6.4e-3,全有限 |
| 卷积 / 线性输出的 fp32 峰值 | 38.2(fp16 上限 65504;没有 Vinca 那种 massive activation) |
| b2 / b4 vs b1(`docs/verify_report_batch_maskrefine.json`) | max abs **0.0**;槽位互换后不变(0.0);CPU 吞吐 b2 0.98×、b4 1.63× |
| 每样本激活峰值 | 10.6 MB(b4:42 MB) |
| release 回读 | 四个文件按 manifest 的 sha256 / 字节数逐个校验一致,没有残留的 `.new` 资产 |
| 端到端(官方示例属性 + 官方 pose mask,seed 42,TAEF2 解码) | `docs/maskrefine-willow-aspen-update-compare.png`:mask · 官方 Willow 24 · 官方 Aspen 8 · **本项目 cfg8** · 官方 Aspen 4 · **本项目 cfg4**。官方图由 CUDA 随机数生成,只比较语义(牛仔迷你裙 / 白袜 / 白运动鞋) |

![mask · Willow 24 · Aspen 8 · ours cfg8 · Aspen 4 · ours cfg4](docs/maskrefine-willow-aspen-update-compare.png)

> 诚实声明:沙箱没有 GPU,fp16 的依据是 CPU 上的 fp16 模拟(PyTorch half),WebGPU 上的真实速度 / 画质没有实测;图结构与上一版 Aspen 相同(仅多了 `token_norm` 的 MUL,文件大 19 KB),浏览器里的 “fully accelerated” 编译结论沿用上一版,这次没有重跑。转换需要约 4 GB 内存 / swap(2 GB 内存的沙箱里要先加 swap,否则写文件时被 OOM kill)。

重新转换并替换 release 的命令与上一节(Mask Refine 更新)相同,另外 `python legit_litert/verify.fp16_sim` 可复现 fp16 数字。

## Anime Aspen Refine(HF bucket `heyanzhuo/samples`,`train-anime-aspen-refine/`)

anime 域的学生模型:网络家族与 Aspen 相同(ConvNeXt 在 18×12,DiT 块在 9×6,I/O 相同),但宽度 / 深度更大(208 / 416 / 704,深度 3 / 4 / 8,11 头,**88.6M** 参数),词表独立(`attributes-anime.json`:3 个 global + 15 个 local 字段,`anime_outfit` 144 种、`anime_hair_style` 84 种 …),**不带 pose 剪影**(网页里始终 `pose_present = 0`)。权重是训练 checkpoint `ema.pt`,`legit_litert/anime.py` 把它改写成带 `run` 配置元数据的 safetensors,之后走和 Aspen 同一套转换 / 校验脚本。

| 文件(pre-release `v0.1.0-pre`) | 说明 | 大小 |
|---|---|---|
| `legit-dit-anime-cfg6.tflite` | **cfg6**(6 步,step 12000):feed 预览 | 355 MB |
| `legit-dit-anime-cfg12.tflite` | **cfg12**(12 步,step 16000):打开卡片后的精修 | 355 MB |
| `attributes-anime.json` | anime 词表 | 17 KB |
| `legit-dit-anime-cfg6-b2.tflite` / `-b4.tflite` | cfg6 的静态 batch 2 / 4(同一份权重,每次调用 N 张**独立**卡片,各自的 t / dt / 属性),anime feed 的 **batch 模式** | 355 MB |
| `legit-taef2-base-decoder-b2.tflite` / `-b4.tflite` | 原版 TAEF2 解码器的 batch 2 / 4(N 个 latent → N 张图) | 5.7 MB |
| `legit-taef2-base-decoder.tflite` / `-encoder.tflite` | **原版 TAEF2**(madebyollin/taef2,未蒸馏)——anime 必须用它解码,leg 的 `legit-taef2-decoder` 是在腿部数据上蒸馏过的 | 5.7 MB |
| `verify_report_anime-cfg6_anime-cfg12.json`, `verify_report_taef2_base.json` | tflite vs PyTorch:max abs ≤ 1.4e-5 | |

* **网页**:feed 顶栏新增 **🦵 Legs / 🎀 Anime** 开关(`?domain=anime` 也可;选择存在 localStorage)。Anime 域有自己的:无尽流卡片生成(`web/src/lib/animefeed.ts`,随机角色 + 主题 chips School / Maid & lolita / Fantasy / Kimono / Cozy / Retro 90s)、For-you 口味模型(独立存储,`foryou.ts`)、6 步预览 + 12 步精修(`cfg12`,低内存模式下 `cfg6×12`)、原版 TAEF2 解码。词表只在切到 anime 时才下载;权重按 manifest 的 sha256 缓存。Studio 暂时只支持 leg 模型(anime 的 Studio 以后再做)。anime feed 的 batch 模式见下一节。
* **实测(沙箱 CPU / Wasm,无 GPU)**:`web/scripts/feed-test.mjs --q domain=anime` 端到端:cfg6 编译 1 s,一张 6 步预览约 5 s,点开后 12 步精修 + 解码成功并得到 PNG;leg feed 回归测试(Aspen cfg4 → cfg4×8)同样通过。WebGPU 的速度 / 画质没有实测。
* **核对(与 bucket 当前版本一致)**:重新下载 `cfg6/ema.pt`、`cfg12/ema.pt`,sha256 与 manifest 的 `models.anime.source_sha256` 逐位相同(`3745a6b0…` / `20f3c953…`);release 上的 `legit-dit-anime-cfg6/12.tflite`、`legit-taef2-base-decoder/encoder.tflite` 回读后与 manifest 的 sha256 一致。
* **fp16(WebGPU 默认精度)**:`docs/fp16_sim_anime.json`——用随机合法属性跑**完整采样轨迹**(cfg6 6 步 / cfg12 12 步),PyTorch float16 对 float32:最终 latent rel L2 0.10–0.15 %,全部有限,fp16 下最大激活约 74(上限 65504),没有 Vinca 那种溢出问题。
* 沙箱只有 2 GB 内存:在同一个页面里先后编译 leg 与 anime 两个模型(Wasm)会被 OOM 杀掉,所以 Legs ↔ Anime 开关只能分别验证两个域(`?domain=anime` 与默认 leg 各自端到端通过);真机 / WebGPU 上权重在 GPU 里,切换时旧模型会被 `delete()`。
* 重新转换并替换 release:

```bash
python -m legit_litert.anime --dest Legit-DiT          # 下载 ema.pt 并改写为 safetensors
python scripts/convert.py --source Legit-DiT --out dist --parts dit --variants anime-cfg6 anime-cfg12 --no-download --merge-manifest
python scripts/convert.py --source Legit-DiT --out dist --parts taef2 --taef2-variant base --no-download --merge-manifest   # 原版 TAEF2
python scripts/verify.py --source Legit-DiT --out dist --variants anime-cfg6 anime-cfg12 --dit-only
GH_TOKEN=... python scripts/release_replace.py dist/legit-dit-anime-*.tflite dist/attributes-anime.json dist/manifest.json   # 权重在前,manifest 最后
```

## Anime feed 的 batch 模式(cfg6 的 b2 / b4)

anime 的无尽 feed 现在和 Aspen / Vinca 一样可以**批量推理**:Settings → Endless feed → Feed inference → Batch size 里选 2 / 4(或 Auto + “Benchmark batch sizes”,`?batch=2|4|auto` 也可),一次 GPU 调用同时推进 N 张卡(各自处在自己的步数上,空位用最近的卡补满),解码也用批量的原版 TAEF2。网页引擎本身是按文件名通用的(`batchName(file, N)`),所以这次的工作是**导出 + 验证 + 上传权重**,网页只改了 Settings 的模型列表 / 下载量估算(anime 用自己的解码器文件)和白名单。

| 文件(pre-release `v0.1.0-pre`) | 说明 |
|---|---|
| `legit-dit-anime-cfg6-b2.tflite` / `-b4.tflite` | 355 MB;与 `legit-dit-anime-cfg6.tflite` 同权重(checkpoint sha256 与 manifest 的 `models.anime.source_sha256` 逐位相同) |
| `legit-taef2-base-decoder-b2.tflite` / `-b4.tflite` | 5.7 MB;原版 TAEF2 解码器的批量版 |
| `verify_report_batch_anime.json`, `verify_report_batch_taef2_base.json` | 验证报告(`docs/` 里也有) |

cfg12(精修)没有转 batch:精修是点开一张卡之后的单卡任务;低内存模式下 `cfg6×12` 复用的就是 feed 模型(包括它的 batch 版,多出来的槽位给最近的卡)。

**验证**(真实权重):

| 对比 | 结果 |
|---|---|
| b2 / b4 vs b1,CPU tflite,每个槽位(`docs/verify_report_batch_anime.json`) | max abs **0.0**;槽位互换后输出不变(swap independence 0.0) |
| 批量解码器 b2 / b4 vs b1(`docs/verify_report_batch_taef2_base.json`) | max abs **0.0**;swap independence 0.0 |
| 静态审计(b1 / b2 / b4 / 解码器 b2 / b4) | 无需检查的算子、无 rank>4、无 int64 / float64、无动态 shape;DiT 1146(b1)/ 1154(b2、b4)个算子(多出来的只是 RESHAPE / TRANSPOSE) |
| CPU 吞吐(沙箱,2 线程) | DiT b2 1.07×、b4 1.09×;解码器 1.0×(CPU 上批量几乎没有收益,收益要看 GPU) |
| 每样本激活峰值(manifest 的 `act_peak_bytes`) | DiT 11.4 MB(b4:45.5 MB),解码器 65.8 MB。anime 的文件之前没有这个字段,网页的内存估算只能用 40 / 80 MB 的猜测值,现在用实测值 |
| **浏览器**(Chromium + LiteRT.js Wasm,`?model=anime&feedseed=…`,`web/scripts/batch-test.mjs --mode parity --model anime`) | 同一条固定种子的 feed,batch 1 vs batch 4(4 张)/ batch 2(3 张):**每张卡逐像素相同**(max \|Δ\| = 0),批量解码器被用上 |
| 浏览器内的批量基准(Settings → Benchmark batch sizes,Wasm) | b1 5.9 s / 卡,b2 5.4 s(1.09×),b4 4.9 s(**1.20×**),与 b1 的最大差 0.0;下载量估算 ≈720 MB |

> 诚实声明:沙箱没有 GPU,WebGPU 上的真实速度 / 画质没有实测(CPU / Wasm 上批量只有 1.1–1.2×)。b2 / b4 的图结构与 b1 相同,只是多一个前导 batch 维(算子集合、数据类型与 Aspen / Vinca 已验证过的 batch 版一样),所以 delegate 的支持情况预期相同,但没有在真实 GPU 上编译确认。Auto 在没跑过基准之前保持 batch 1。

**这次顺手修的转换脚本问题**:`scripts/convert.py --taef2-variant base` 每次都整体覆盖 manifest 的 `taef2.base`,只转解码器(例如批量版)时会把 encoder 的权重记录丢掉;现在改成合并。

```bash
python -m legit_litert.anime --dest Legit-DiT                  # 只需要 cfg6 时:fetch_anime(Path("Legit-DiT"), ("cfg6",))
# 先把 release 的 manifest.json 放进 dist/(--merge-manifest 会在它上面更新)
python scripts/convert.py --source Legit-DiT --out dist --parts dit --variants anime-cfg6 --batch 2 4 --no-download --merge-manifest
python scripts/convert.py --source Legit-DiT --out dist --parts taef2-decoder --taef2-variant base --batch 2 4 --no-download --merge-manifest
python scripts/verify_batch.py --single dist/legit-dit-anime-cfg6.tflite --batched dist/legit-dit-anime-cfg6-b2.tflite dist/legit-dit-anime-cfg6-b4.tflite --out dist/verify_report_batch_anime.json
python scripts/verify_batch.py --single dist/legit-taef2-base-decoder.tflite --batched dist/legit-taef2-base-decoder-b2.tflite dist/legit-taef2-base-decoder-b4.tflite --out dist/verify_report_batch_taef2_base.json
python scripts/add_memory_to_manifest.py --manifest dist/manifest.json dist/legit-dit-anime-cfg6*.tflite dist/legit-dit-anime-cfg12.tflite dist/legit-taef2-base-decoder*.tflite
GH_TOKEN=... python scripts/release_replace.py dist/legit-taef2-base-decoder-b2.tflite dist/legit-taef2-base-decoder-b4.tflite dist/legit-dit-anime-cfg6-b2.tflite dist/legit-dit-anime-cfg6-b4.tflite dist/verify_report_batch_*.json dist/manifest.json   # 权重在前,manifest 最后
# 浏览器里 batch1 vs batch4 出图对照
cd web && ASSET_DIR=<release files> node scripts/serve-local.mjs & PW_DIR=<playwright dir> node scripts/batch-test.mjs --mode parity --backend wasm --batch 4 --model anime
```

## Vinca(新蒸馏架构,HF `vinca/`)

HF 新增 `vinca/`:**Vinca**(Oleander 的稠密学生,76.8M 参数)的两个蒸馏——`vinca/cfg8.safetensors`(8 步,step 6400)和 `vinca/cfg4.safetensors`(4 步,step 4800,也可跑 8 步)。与 Aspen(61.1M)相比,**DiT 块不只在最低分辨率(9×6)**,在**中间分辨率(18×12)也有**(`widths 192/512/768`,`depths 2/1/6`,中间层 8 头 / MLP 1536),所以细节(裙摆、袜口轮廓)更利落,代价是约 25% 的算力。I/O、词表(`vinca/cache/attributes.json` 与 mask-refine 的**逐字节相同**,共用 `attributes-maskrefine.json`)、采样方式都与 Aspen 一样,所以网页引擎不用改接口。

转换脚本的改动(`legit_litert/dit.py`、`scripts/convert.py`):中间分辨率 DiT 块走同一套 GPU 友好改写(split-half RoPE、拆开的 QKV / MLP、`1/√d` 并入 q 的 RoPE 表),各块的头数 / MLP 宽度 / `rope_theta` 从 checkpoint 与 config 推断;变体 `vinca`、`vinca-cfg4`;manifest 里每个文件带 `family`(`aspen` / `vinca`),网页的“Aspen / Vinca”选择读它。

| 文件 | 说明 | 大小 |
|---|---|---|
| `legit-dit-vinca-cfg8.tflite` / `legit-dit-vinca-cfg4.tflite` | Vinca 8 步(Studio)/ 4 步(feed 与 8 步精修),batch 1 | 479 MB |
| `legit-dit-vinca-cfg4-b2.tflite` / `-b4.tflite` | Vinca feed 模型的静态 batch 2 / 4(同一份权重,每次调用 N 个独立样本),网页的 batched feed 用 | 479 MB |

**验证**(真实权重):

| 对比 | 结果 |
|---|---|
| tflite(CPU) vs 原版 PyTorch,cfg8 / cfg4,有 / 无 pose(`docs/verify_report_vinca.json`) | max abs ≤ 8.6e-6 |
| 卷积 / 线性输出的 fp32 峰值(fp16 上限 65504) | 18.9(旧权重;新权重见下一节) |
| 静态审计(b1 / b2 / b4) | 无需检查的算子、无 rank>4、无 int64、无动态 shape;922 / 930 个算子,与 Aspen 同一批 GPU delegate 支持集合 |
| b2 / b4 vs b1(`docs/verify_report_batch_vinca.json`) | max abs 5.5e-6;槽位互换后输出不变(swap independence 0.0);CPU 吞吐 b2 1.12×、b4 1.21× |
| 每样本激活峰值(manifest 的 `act_peak_bytes`) | 11.6 MB(b1 → b4 线性增长:46 MB) |
| **浏览器**(Chromium + LiteRT.js,`?model=vinca`) | b1 / b2 / b4 的 Vinca DiT 与批量 TAEF2 解码器在 WebGPU 上均为 **`fully accelerated`**;Wasm 下 batch 4 与 batch 1 出图几乎一致(4 张卡里 3 张逐像素相同,另一张最大差 1 个 8 位色阶) |

> 诚实声明:沙箱没有真实 GPU。WebGPU 这一项是在 SwiftShader 软件后端上看 LiteRT.js 的编译结论(“fully accelerated” = 整图被 delegate 接管),没有测到真实显卡上的速度;软件后端也跑不动 Vinca 的整条推理(沙箱内存不够,页面崩溃),所以数值正确性来自 CPU / Wasm 的对照,fp16 的依据是激活峰值远小于 fp16 上限。

网页:`?model=vinca`、Studio 卡片、Settings、feed 栏的 chip 都能切换;`api/asset.js` 的白名单已加入 b2 / b4 文件。

```bash
python -c "from pathlib import Path; from legit_litert import fetch as f; [f.download(r, Path('Legit-DiT'), force=True) for r in (*f.SMALL, 'vinca/cfg8.safetensors', 'vinca/cfg4.safetensors')]"
# 先把 release 的 manifest.json 放进 dist/(--merge-manifest 会在它上面更新)
python scripts/convert.py --source Legit-DiT --out dist --parts dit --variants vinca vinca-cfg4 --no-download --merge-manifest
python scripts/convert.py --source Legit-DiT --out dist --parts dit --variants vinca-cfg4 --batch 2 4 --no-download --merge-manifest
python scripts/verify.py --source Legit-DiT --out dist --variants vinca vinca-cfg4 --dit-only
python scripts/verify_batch.py --single dist/legit-dit-vinca-cfg4.tflite --batched dist/legit-dit-vinca-cfg4-b2.tflite dist/legit-dit-vinca-cfg4-b4.tflite --out docs/verify_report_batch_vinca.json
python scripts/add_memory_to_manifest.py --manifest dist/manifest.json dist/legit-dit-vinca-cfg4-b*.tflite
GH_TOKEN=... python scripts/release_replace.py dist/legit-dit-vinca-cfg4-b2.tflite dist/legit-dit-vinca-cfg4-b4.tflite dist/verify_report_batch_vinca.json dist/manifest.json   # 权重在前,manifest 最后
# 浏览器里 batch1 vs batch4 出图对照(需要 playwright-core 与本地资产目录)
cd web && ASSET_DIR=<release files> node scripts/serve-local.mjs & PW_DIR=<playwright dir> node scripts/batch-test.mjs --mode parity --backend wasm --batch 4 --model vinca
```

## Vinca 更新(HF `d79c39bf`,十个 epoch 续训后)

HF 的 `vinca/` 在 `d79c39bf`(“Update Oleander and Vinca after the ten-epoch continuation”)里换了权重,架构 / 配置 / 词表都没变(`vinca/cfg8.safetensors` step 6400、`vinca/cfg4.safetensors` step 4800;checkpoint sha256 与 `vinca/manifest.json` 一致)。已重新转换并替换 pre-release `v0.1.0-pre` 里的 `legit-dit-vinca-cfg8.tflite`、`-cfg4.tflite`、`-cfg4-b2.tflite`、`-cfg4-b4.tflite`、`verify_report_vinca.json`、`verify_report_batch_vinca.json` 和 `manifest.json`(新增 `fp16_sim_vinca.json`;manifest 的 `models.vinca` 里记录了 `hf_revision` 与源 checkpoint 的 sha256)。网页按 sha256 缓存权重,用户下次打开会自动取新文件,前端不用改。

**这次发现并修复的真问题(fp16)**:新权重的残差流里出现了“massive activations”(`bottleneck.0` 起 |x| 最大约 225 → 322 → 400),`token_norm` 里的 `d*d` 在 fp16 下一旦 |d| ≥ 256 就超过 65504 变成 inf,整个 token 的归一化输出被置 0。fp32 / CPU 完全看不出来(tflite vs PyTorch 仍是 1e-5),但 **fp16 模拟下 DiT 输出的相对 L2 误差是 3.1%,旧权重只有 0.10%**——WebGPU 默认走 fp16 的话会出图变差。逐层定位:误差恰好从第一个输入峰值超过 256 的块(`bottleneck.2`)开始。修法与 VAE GroupNorm 相同:平方前先乘 `1/16`(2 的幂,fp32 下精确),方差算完再乘回 `256`(`legit_litert/ops.py: token_norm`),数学上等价,上限放宽到 |d| < 4096。回归测试:`tests/test_fp16_norm.py`。

| 对比(新权重) | 结果 |
|---|---|
| tflite(CPU) vs 原版 PyTorch,cfg8 / cfg4,有 / 无 pose(`docs/verify_report_vinca.json`) | max abs ≤ 1e-5 |
| **fp16 模拟 DiT 输出 vs fp32**(`docs/fp16_sim_vinca.json`) | 修复前 rel L2 3.1%(cfg4)→ **修复后 0.12%**(cfg8 / cfg4,max abs 7.6e-3 / 6.3e-3,全有限) |
| 卷积 / 线性输出的 fp32 峰值 | 84.4(旧权重 18.9;fp16 上限 65504) |
| 静态审计(b1 / b2 / b4) | 无需检查的算子、无 rank>4、无 int64、无动态 shape;算子 954 / 962(原 922 / 930,多出来的是 `token_norm` 的 MUL) |
| b2 / b4 vs b1(`docs/verify_report_batch_vinca.json`) | max abs **0.0**;槽位互换后不变(0.0);CPU 吞吐 b2 1.06×、b4 1.22× |
| 每样本激活峰值 | 11.6 MB(b4:46 MB) |
| release 回读 | 四个文件按 manifest 的 sha256 / 字节数逐个校验一致 |
| 端到端(官方示例属性 + 官方 pose mask,seed 42,TAEF2 解码) | `docs/vinca-update-compare.png`:mask · 官方 Oleander 24 · 官方 Vinca 8 · **本项目 cfg8** · 官方 Vinca 4 · **本项目 cfg4**。官方图由 CUDA 随机数生成,只比较语义(牛仔迷你裙 / 白袜 / 白运动鞋) |

![mask · Oleander 24 · Vinca 8 · ours cfg8 · Vinca 4 · ours cfg4](docs/vinca-update-compare.png)

> 诚实声明:沙箱没有 GPU,所以 fp16 的依据仍是 CPU 上的 fp16 模拟(PyTorch half),不是真实 WebGPU 的实测;这次 **没有** 重新转换 Aspen / original 的文件(它们的残差流峰值远低于 256,fp16 模拟本来就正常),但共享的 `token_norm` 已改,之后重新转换它们也会带上这个修复(fp32 结果不变)。浏览器里 b1 / b2 / b4 的 “fully accelerated” 编译结论沿用上一版 Vinca(同一图结构,仅多了 MUL),这次没有重跑。

重新转换并替换 release(令牌只放环境变量):

```bash
python -c "from pathlib import Path; from legit_litert import fetch as f; [f.download(r, Path('Legit-DiT'), force=True) for r in (*f.SMALL, 'vinca/cfg8.safetensors', 'vinca/cfg4.safetensors')]"
# 先把 release 的 manifest.json 放进 dist/
python scripts/convert.py --source Legit-DiT --out dist --parts dit --variants vinca vinca-cfg4 --no-download --merge-manifest
python scripts/convert.py --source Legit-DiT --out dist --parts dit --variants vinca-cfg4 --batch 2 4 --no-download --merge-manifest
python scripts/verify.py --source Legit-DiT --out dist --variants vinca vinca-cfg4 --dit-only
python scripts/verify_batch.py --single dist/legit-dit-vinca-cfg4.tflite --batched dist/legit-dit-vinca-cfg4-b2.tflite dist/legit-dit-vinca-cfg4-b4.tflite --out dist/verify_report_batch_vinca.json
python scripts/add_memory_to_manifest.py --manifest dist/manifest.json dist/legit-dit-vinca-*.tflite
GH_TOKEN=... python scripts/release_replace.py dist/legit-dit-vinca-cfg4.tflite dist/legit-dit-vinca-cfg8.tflite dist/legit-dit-vinca-cfg4-b2.tflite dist/legit-dit-vinca-cfg4-b4.tflite dist/verify_report_vinca.json dist/verify_report_batch_vinca.json dist/manifest.json   # 权重在前,manifest 最后
```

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

## TAEF2(tiny VAE)

[madebyollin/taef2](https://huggingface.co/madebyollin/taef2)(MIT)和 FLUX.2 VAE 用同一套 latent 接口,但只有 10.7 MB。`legit_litert/taef2.py` 把它重写成 GPU 友好版本并转成 LiteRT:

* **直接吃 DiT 输出的归一化 latent**(模型卡里的 diffusers wrapper 用的是恒等 BatchNorm),所以不像 `legit-vae-decoder` 那样需要折叠 BN;接口同为 `(1,36,24,32) NHWC → (1,288,192,3)`,输出已映射到 [-1,1](不 clamp,demo 在转 8bit 时 clamp)。
* `Clamp = tanh(x/3)*3` 的 `*3` 折进第一个卷积;`[0,1]→[-1,1]` 折进最后一个卷积;ReLU 被融合进 CONV_2D。
* 中间块的 `GroupNorm(4,256)` 用 `GroupNormG`(MEAN/SUB/MUL/RSQRT + 1×1 conv,无 5D);编码器的 stride-2 卷积用显式对称 PAD + VALID conv(避免 TFLite SAME 对 stride 2 的非对称填充)。
* 解码器 92 个算子:`CONV_2D×47, ADD×16, MUL×13, MEAN×6, SUB×3, RSQRT×3, RESIZE_NEAREST_NEIGHBOR×3, TANH×1`;审计无需检查的算子、无 rank>4 / int64 / 动态 shape。

| 验证 | 结果 |
|---|---|
| tflite(CPU) vs 原版 `taesd.py`(解码器 / 编码器) | 3e-6 / 3e-6(最大绝对误差) |
| fp16 模拟(CPU) 解码器 / 编码器 | 3.8e-3 / 4.1e-3(8bit 1 LSB = 7.8e-3) |
| **浏览器 WebGPU(LiteRT.js)解码器**,真实 latent,fp32 | **`fully accelerated`**,与 CPU 参考相差 8.7e-6 |
| 浏览器 WebGPU 编码器 | **`fully accelerated`**,输出与 CPU 相同(~1e-6) |
| 真实 latent 质量(FLUX.2 VAE 编码一张图 → 两个解码器) | FLUX.2 VAE 41.2 dB;TAEF2 34.5 dB(对原图);TAEF2 对 FLUX.2 VAE 解码 34.7 dB |
| Wasm(CPU)端到端 seed 42 的 VAE 解码耗时 | TAEF2 **0.75 s**,FLUX.2 VAE 17.2 s |
| SwiftShader 软件 WebGPU 解码耗时 | TAEF2 **8 s**,FLUX.2 VAE ≈ 3 min |

![FLUX.2 VAE(左)vs TAEF2(右),同一 latent](docs/decoder-compare.png)

### 蒸馏版 TAEF2 decoder(`taef2-distill.safetensors`)

[`heyanzhuo/Legit-DiT/taef2-distill.safetensors`](https://huggingface.co/heyanzhuo/Legit-DiT/blob/main/taef2-distill.safetensors) 是在 Legit-DiT 自己的数据上微调的 TAEF2。与原版比:key / shape / dtype 完全一致(158 个张量),**只有 decoder 变了**(79/79 个张量,权重相对差 9.8%),**encoder 的 79 个张量与原版逐位相同**,所以同一套 GPU 友好图、同样的算子,直接转换即可,release 里只替换了 `legit-taef2-decoder.tflite`(文件名不变,manifest 的 sha256 变化,浏览器会自动重新下载)。

| 验证(真实权重) | 结果 |
|---|---|
| tflite(CPU) vs 原作者 `taesd.py`(同一份蒸馏权重) | 解码器 4e-6,编码器 3e-6(最大绝对误差) |
| fp16 模拟(CPU),解码器 | 4.5e-3(8bit 1 LSB = 7.8e-3),全部有限;真实 latent 上卷积激活峰值 17.6(fp16 上限 65504) |
| **16 个真实 DiT latent**(随机属性 + 随机 seed,cfg8 × 8 步),以 FLUX.2 VAE 解码为参考的 PSNR | **原版 taef2 31.3 dB → 蒸馏版 34.3 dB(平均 +3.0 dB,16/16 都提升,+2.5 ~ +3.8 dB)** |

![FLUX.2 VAE | 原版 taef2 | 蒸馏版 taef2,同一 latent](docs/taef2-distill-compare.png)

> 诚实声明:蒸馏版明显更接近 FLUX.2 VAE(更准的颜色和纹理),但按 PSNR 衡量并不是"数学无损"(34.3 dB,不是 ∞)。上表是 CPU 上的数值结果;沙箱没有 Chromium / GPU,**新 decoder 没有重新在浏览器 WebGPU 上跑过**——图结构、算子、shape 与旧版完全相同(旧版已验证 `fully accelerated`),只有权重数值不同。

```bash
python -m legit_litert.fetch --dest Legit-DiT --taef2                       # 蒸馏版 + 原版 + taesd.py
python scripts/convert.py --source Legit-DiT --out dist --parts taef2-decoder --merge-manifest   # 默认 --taef2-variant distill
python scripts/verify.py  --taef2 --source Legit-DiT --out dist                                  # 与 taesd.py 对照
# 真实 latent 上 原版 vs 蒸馏版(以 FLUX.2 VAE 为参考),需要 release 里的 DiT / VAE decoder
python scripts/compare_taef2.py --dist <release-files> --base-decoder old/legit-taef2-decoder.tflite \
    --distill-decoder dist/legit-taef2-decoder.tflite -n 16 --save-latents lat.npy --grid docs/taef2-distill-compare.png
# 想回到原版:--taef2-variant base
```

> 上面的 PSNR / 对比图是**原版** TAEF2(蒸馏前)的数字:细节略软于 FLUX.2 VAE,换来 35× 小、20×+ 快。fp16 同样**没法在软件 WebGPU 上验证**(SwiftShader 无 `shader-f16`),依据是 CPU fp16 模拟。

```bash
# cfg4 蒸馏版:python scripts/convert.py --source Legit-DiT --out dist --parts dit --variants original-cfg4 --merge-manifest
python -m legit_litert.fetch --dest Legit-DiT --taef2                    # taef2-distill.safetensors(蒸馏版,默认)+ taef2.safetensors(原版)+ taesd.py(仅对照用)
python scripts/convert.py --source Legit-DiT --out dist --parts taef2-decoder taef2-encoder --merge-manifest
python scripts/verify.py  --taef2 --source Legit-DiT --out dist          # 加 --vae-ref-dir D --image X.png 做真实 latent 质量对比
```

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

> **默认配置(淘汰旧的无 mask 生成模型)**:mask-refine(Feather Mix V2)训练更多、效果更好,因此 demo 只加载 mask-refine 学生模型:Feed 用 `legit-dit-maskrefine-cfg4`,Studio / 点开卡片的 8 步精修用 `legit-dit-maskrefine-cfg8`,词表为 `attributes-maskrefine.json`。Feed 默认 **Silhouette-guided**(每张卡带腿部剪影),可在 Settings 里切到 “Attributes only”(告诉模型没有 mask,由它自己画腿)。旧的 `original` 学生(`legit-dit-original-*`)不再被前端加载(文件仍留在 release 里,转换脚本也仍支持);保存在浏览器里的旧偏好(`legit.feed.v1`)不再沿用,所有人从新默认开始。

* Studio 只有 mask-refine CFG 8(可在画布上画姿态剪影,留空 = 无 mask),全部属性下拉框,seed,历史,PNG 下载
* **解码器可选**:默认 **TAEF2 蒸馏版**(5.7 MB,几乎瞬时),界面里一键切回 FLUX.2 VAE(200 MB,更锐利);release 里没有 TAEF2 文件时自动退回 VAE。TAEF2 很小,低内存模式下也和 DiT 同时驻留
* 低内存模式(默认在 `deviceMemory < 8` 时开启):同一时刻只驻留一个模型
* GPU 精度 fp16 / fp32;fp16 产生 NaN 时提示并切到 fp32

### Mask 引导的 Feed(Settings → Endless feed,或 feed 栏上的 🦵 按钮,或 `?mask=1`)

* 用 **Feather Mix V2 mask-refine cfg4**(release 里的 `legit-dit-maskrefine-cfg4.tflite`,现为 Willow/Aspen 的 **Aspen 4**,HF `01f8e50d` 重新转换,sha256 与 manifest 一致)代替 original cfg4;点开卡片的 8 步精修用 mask-refine cfg8。
* 腿模 + 羽化已移植为 TypeScript(`web/src/lib/legrig.ts`,姿势 / 相机 / IK 对应 HF `mask-refine/leg-mask/leg_rig.py` / `generate_mask.py`)。**v2 剪影更圆润、更像真人**(见下图):腿沿平滑中心线扫掠(膝盖是弧线不是折角),大腿—小腿—脚踝按人体比例变化,骨盆底部做成圆拱、髋与大腿衔接(没有髋部台阶和“方顶”的腿缝),鞋是 16 截面 × 32 段放样;栅格先做闭运算(交叉腿之间的细缝/小洞像真人一样合上)、再圆角化并给软边,**然后**才是 2 px 高斯羽化。因此 mask 不再与 Python 版逐像素一致(v1 的 IoU 0.998 仅适用于旧版)。6 个姿势 × 多个相机视角 × 3 种体型 × 4 类鞋,首次使用时在空闲时间预渲染并缓存,生成时不再等 CPU 光栅化。
* 每张卡:随机选一个 `garment_description`,由它推出 outfit / 颜色 / 材质 / 光泽 / 图案 / 风格;`leg_build`、`shoe_type`、`leg_pose` 由 mask 决定(互相一致),其余属性随机。mask-refine 使用自己的词表 `attributes-maskrefine.json`(global 12 × 19、local 20 × 465)。
* Settings 里可切换 “Attributes only / Mask-guided”,并预览缓存的姿势;mask-refine cfg4 也出现在离线保存列表里。

![leg mask v1(上)→ v2(下):更圆润、没有髋部台阶和方顶腿缝](docs/leg-mask-v2.png)
*同样的 24 个 姿势/体型/鞋/视角:上为旧版、下为 v2(96×144 mask,放大 2 倍)*

![mask-guided feed:左 mask,右 maskrefine-cfg4 4 步 + TAEF2](docs/mask-feed-sample.png)
*上图由 TS 的 feed 逻辑随机出 6 张卡(labels + mask),用 release 里的真实 `maskrefine-cfg4` + `taef2-decoder` 在 CPU(LiteRT)上 4 步生成。沙箱里没有可运行的 Chromium/GPU,因此浏览器 UI 与 WebGPU 路径没有在这里实测。*

### 无尽 Feed 模式(`#feed`)

顶部切换 **Endless feed**:Pinterest 式瀑布流,一直往下滚,图片全部在浏览器里现场生成。

| 阶段 | 模型 | 说明 |
|---|---|---|
| feed 预览 | `legit-dit-original-cfg4`(**4 步**)+ TAEF2 | 随机属性 + 随机 seed,后台预生成;**当前屏优先,往下最多预缓存 5 整屏**(Wasm 后端只预缓存 1 屏) |
| 点开图片 | cfg8(8 步)或 cfg4×8 + TAEF2 | **同一个 seed、同一份噪声**立即重新生成 8 步图,完成后淡入替换预览。这就是最终图(无超分),保存为无损 PNG |

* **每屏数量按窗口宽高比自动决定**:列数由宽度决定(手机 2 列、平板 3 列、桌面 5–8 列),每屏行数由高度 / 卡片高度决定。例:390×844 → 2×4=7 张/屏,1280×800 → 5×2=12,1920×1080 → 7×3=22。卡片高度有 2:3 / 3:4 / 5:6 几档裁切以保留瀑布流的参差感(放大查看始终是完整 2:3)。
* **预览→8 步的替换是"无痕"的**:新图先 `decode()`,再以完全相同的几何叠在旧图上淡入,没有加载态、没有位置跳动;右侧面板和底部发丝线只显示进度。键盘 ←/→ 切图,Esc 关闭,**Edit in Studio** 把属性 + seed 带回 Studio。
* **调度**:所有 GPU 工作拆成最小原子(一个 DiT 步 / 一次解码 / 一次编译),在同一个循环里串行执行,每个原子之后重新决策 —— 点开图片触发的精修可以在**步级别**插队后台 feed,已算好的 feed 步不会丢。HQ 权重(cfg8,243 MB)在 feed 起来后于后台下载,当前屏完成后才编译;低内存模式下 8 步直接复用 cfg4(同一个已编译模型,不再多占一份)。
* 出错处理:fp16 在 GPU 上产出 NaN/常量 → 整个 feed 切 fp32 并重算在途图片;cfg8 编译失败 → 退到 cfg4×8。
* URL 参数:`?backend=wasm|webgpu`、`?precision=fp32|fp16`、`?lowmem=1|0`。

```bash
# feed 的端到端测试(无头 Chromium,Wasm 后端)
cd web && npm run build && ASSET_DIR=/path/to/release-files node scripts/serve-local.mjs &
PW_DIR=/path/with/playwright-core node scripts/feed-test.mjs --backend wasm --ready 4 [--lowmem 0]   # 4 步 → 8 步 全流程
PW_DIR=... node scripts/feed-scroll-test.mjs                                                        # 每屏数量 / 滚动优先级 / 预缓存范围
```

| 验证(真实权重) | 结果 |
|---|---|
| cfg4 tflite(CPU)vs 原版 PyTorch(DiT,有/无 pose) | ≤ 7.2e-6(`docs/verify_report_original-cfg4.json`) |
| cfg4 元数据 | `sampling_steps=[4,8]`,shift 3.0,与 8 步共用同一采样时间表 |
| 浏览器 feed(Wasm):4 步预览 → 8 步 | 全流程通过(cfg4×8 与 cfg8 两种 HQ 模型都测过) |

> 同样的诚实声明:沙箱没有真 GPU,feed 里的 DiT 没有在 WebGPU 上跑过(软件 WebGPU 要 4–5 GB);cfg4 与 cfg8 是同一结构、同一套算子,cfg8 的 WebGPU 全加速结论适用。

### 低功耗平滑滚动模式(Settings → Endless feed → Scrolling,feed 栏 🐢,或 `?smooth=1|0`)

给滑动时会掉帧的弱设备(低端手机 / 核显)用的选项。开启后:

* **滑动时不起新的 GPU 活**:`web/src/lib/scrollActivity.ts` 监听 `scroll / wheel / touchmove / 翻页键`(惯性滚动也会持续触发 `scroll`,所以手指离开后的滑行也算),最后一个事件之后静止 160 ms 才算"空闲"。引擎的调度循环(`FeedEngine.pick`)在滑动期间不再开始任何 feed 原子(DiT 一步 / 一次解码)和 8 步模型的后台编译 —— 已经在跑的那一个原子会先跑完(原子本来就是最小粒度)。
* **一停下就全速**:空闲后原子之间不再留一帧给合成器(普通模式是 `requestAnimationFrame` 一次),连续跑满。
* **预加载上限更大**:滑动要损失生成时间,所以往下预生成 **12 屏**(WebGPU,普通模式 5 屏)/ **3 屏**(Wasm,普通模式 1 屏),占位卡片的铺设也随之加深(`prefetchScreens()` in `config.ts`)。
* 点开图片的 8 步精修**不受影响**(那时 feed 没在滚动);feed 的 HUD(状态胶囊)里会显示 `on hold while scrolling / generating at full speed`。
* 默认关闭;`?smooth=` 只对本次加载生效,设置保存在 localStorage。

> 修复说明:最初那次提交引用了 `scrollActivity.ts` 却漏提交了该文件,`tsc` / `vite build` 会失败,所以这个模式一直没有真正发布;现已补上。🐢 开关也从横向滚动的 chip 条里挪到了状态胶囊旁边(手机上始终可见)。
> 验证:`web/scripts/scroll-activity-test.mjs`(esbuild 打包 + jsdom)覆盖:页面 scroll / wheel / 手指拖动(含停顿)/ 翻页键 → 保持"滑动中"、静止 160 ms 后空闲回调只触发一次、内层元素滚动与点按抖动被忽略、取消订阅;类型检查与构建通过。真机掉帧改善没有在沙箱里测(没有 GPU / 触屏 / 可运行的浏览器)。

### Feed 推理设置:fp16 与批量推理(Settings → Feed inference)

**GPU 精度(仅 feed)**:Auto(GPU 有 `shader-f16` 且之前没在这块 GPU 上失败过就用 fp16)/ **Allow fp16** / fp32 only。fp16 出现 NaN / 全常数输出时,整个 feed 自动切回 fp32 并重算在途卡片;Auto 会记住"这块适配器上 fp16 不行"(可在设置里忘掉)。没有 `shader-f16` 的 GPU 上 fp16 选项直接禁用(否则 LiteRT.js 会生成无效 WGSL、GPU 静默返回 0)。URL:`?feedprec=auto|fp16|fp32`。

**批量推理**:release 里多了同权重的静态 batch 版本 `legit-dit-{original,maskrefine}-cfg4-b{2,4}.tflite` 和 `legit-taef2-decoder-b{2,4}.tflite`(`scripts/convert.py --batch 2 4`,`legit_litert/dit.py` 的 `batch` 参数)。批里的每个样本有**自己的** `t / dt / 属性 / pose mask / pose_present`,所以处于不同步数的卡片可以放进同一次调用;不满一批时用第 0 个样本补位(输出丢弃)。feed 调度:一次 DiT 调用推进最多 N 张卡(各自的步数),解码时凑够 N 张就用 batch 解码器;点开卡片的 8 步精修(cfg4×8 时)占一个槽位,其余槽位给最近的 feed 卡片,不浪费。

**安全内存**:浏览器**无法**得知空闲 GPU 显存,所以做成设置:*GPU memory budget*(MB,默认 Auto = `navigator.deviceMemory` 的 30%,上限 3 GB、下限 768 MB;`?mem=<MB>`)。页面按 `权重(文件大小,fp16 也按 fp32 计) + 激活峰值×batch(fp16 减半、×1.5 余量) + TAEF2 解码器 + 8 步 cfg8(如果是独立文件) + 256 MB 运行时` 估算每个 batch 的占用(`act_peak_bytes` 来自转换时对 tflite 图的活跃张量分析,写在 manifest 里),**超过预算的 batch 不会被使用**(设置里有每档估算条形图)。`?batch=<n>|auto`;Auto 在跑过基准之前保持 1,CPU(Wasm)上也保持 1。设置里的 **⏱ Benchmark batch sizes** 会在你的设备上逐个下载 / 编译 b1、b2、b4(同一时刻只驻留一个 DiT,feed 暂停),测 DiT 一次调用的耗时、N 张逐张解码 vs batch 解码、以及批量输出与单张输出的最大差;"每张成品卡"(4 步 DiT + 解码)至少快 8% 才会把 Auto 设为该 batch。

| 实测(真实 cfg4 权重) | 结果 |
|---|---|
| batch 版 vs b1(CPU tflite,每个槽位,互换两个样本检查槽位独立) | DiT b2 / b4、TAEF2 decoder b2 / b4:**最大绝对误差 0.0**(`docs/verify_report_batch.json`,release 里也有 `verify_report_batch_*.json`) |
| CPU(XNNPACK,2 线程)DiT 每样本耗时 | b1 92.1 ms → b2 84.3 ms(**1.09×**)→ b4 79.4 ms(**1.16×**) |
| CPU 解码器每样本耗时 | b1 166 ms,b2 / b4 **0.99×**(没有收益,CPU 已被算力吃满) |
| 激活峰值(fp32,单样本,活跃张量分析) | DiT **10.4 MB**,TAEF2 解码器 **65.8 MB**;权重 243 MB 才是大头,所以 b4 的 DiT 只多 ≈31 MB(解码器 b4 ≈ +200 MB,是批量里最贵的部分) |
| 无头 Chromium(Wasm),`?feedseed` 固定同一个 feed,batch 1 vs batch 4(`web/scripts/batch-test.mjs --mode parity`) | 前 4 张卡**逐像素相同**(max Δ = 0),batch 4 的调度日志里确实是 `feed #0 #1 #2 #3 … (batch 4)`、混合步数 |

> 诚实声明:**WebGPU 上的加速没有在沙箱里测到**(没有真 GPU,软件 WebGPU 没有 `shader-f16` 且要 4–5 GB)。CPU 数字说明"批量几乎不改变算力瓶颈"(+9% ~ +16%);GPU 上的潜在收益来自少量的"每次调用固定开销"(读回同步、每个原子后等一帧)和更好的占用率,这取决于设备,所以做成了设备上的基准而不是默认开启。沙箱(cgroup 1.6 GB)里,设置页的基准在无头 Chromium 中被 OOM kill(DiT 权重编译 + 首次运行时 Wasm 堆约 1.5 GB),所以**基准 UI 只做了类型检查,没有端到端跑通**;批量 feed 本身在同样的环境里跑通了(上表最后一行)。fp16 同样没法在软件 WebGPU 上验证,依据是之前的 CPU fp16 模拟 + 失败时回退 fp32 的逻辑。

```bash
# 导出 batch 版(与 b1 同权重)并验证
python scripts/convert.py --source Legit-DiT --out dist --parts dit taef2-decoder --variants original-cfg4 maskrefine-cfg4 --batch 2 4 --merge-manifest
python scripts/verify_batch.py --single legit-dit-original-cfg4.tflite --batched dist/legit-dit-original-cfg4-b2.tflite dist/legit-dit-original-cfg4-b4.tflite
python scripts/add_memory_to_manifest.py --manifest dist/manifest.json dist/*.tflite     # act_peak_bytes
```

### 下载源:Vercel / ghproxy

权重从 GitHub pre-release 拉取。设置(⚙)里可选 **Auto**(先走同源 `/api/asset`,慢或不通再换 ghproxy 镜像)、**ghproxy**(公共 GitHub 镜像,国内通常更快;可测速、可指定镜像、可填自定义镜像前缀)、**Vercel**。所有来源都用 `manifest.json` 里的 sha256 校验,镜像返回错误/过期字节只会换下一个源。URL 参数:`?source=auto|vercel|ghproxy`、`?ghproxy=https://my-mirror`。

**下载进度不会回退(续传设计)**:下载按 8 MiB 分块、4 路并发(遇到失败自动降并发),每块断了从已收到的字节处用 `Range` 续传。已收字节保存在按 sha256 为 key 的"部分下载仓库"里(`web/src/lib/download.ts`),**即使整次调用失败也保留**——引擎自己的自动重试、设置里的重试、Feed 的 *Retry*、换镜像都从已有进度继续,进度条从已保留的字节处起步,不再每次从 0 爬到 ~15% 再掉回去。要点:

* 下载失败(`DownloadError`)不会再被当成 "WebGPU 失败" 去触发 Wasm 回退(那会清空并重下);
* 镜像对某一块偶发返回 `200`(缓存未命中)只算一次失败重试,不会把整个源判为"不支持 Range"而从字节 0 重来;不支持 Range 的源走单流回退时,已经读过的分块也保留;
* 只有 sha256 校验失败才会真正归零;若校验失败前只有一个源提供过字节,该镜像本次不再使用(过期/损坏的镜像缓存);
* 失败后保留的缓冲区最多 2 个且合计 ≤ 600 MB(LRU),成功后立即释放。

回归测试:`cd web && node scripts/download-test.mjs`(断连 / 卡死 / 429 / 无 Range / 404 / 死源 / 错 hash / 偶发 200 / 跨调用续传)。2026-12 起对 GitHub 与 6 个镜像逐一核对过 `legit-dit-original-cfg4`、`legit-taef2-decoder` 的 sha256,与 manifest 一致,权重本身没有问题。

### PWA(可安装 / 离线运行)

* **安装**:带 manifest + 图标(any / maskable / apple-touch),Chromium 系浏览器在页头和设置里出现 *Install*,iOS 在设置里提示"分享 → 添加到主屏幕"。`viewport-fit=cover` + safe-area,安装后全屏(standalone),系统返回键/手势先关闭放大查看而不是退出应用。
* **Service Worker**(`web/public/sw.js`,手写,无构建依赖):缓存应用壳(解析 `index.html` 引用的所有资源)、`/wasm/*` LiteRT 运行时、图标;导航请求"网络优先 4 s 超时回退缓存",所以新部署立刻生效、断网也能启动。`/api/*`、跨域(ghproxy / GitHub)和 Range 请求不经过它。长期驻留的已安装应用回到前台时会检查新版本并弹出 *Reload* 提示。
* **离线模型**:权重由页面自己下载、校验并存入 Cache Storage(按 sha256 为 key,换了权重自动更新、不会重复下载)。设置 → *App & offline* 里可一键 *Save feed essentials*(cfg4 + TAEF2,约 249 MB)或单独保存/删除每个模型,显示占用并可申请持久化存储。`manifest.json` / `attributes.json` 也有本地副本:网络 3 s 内没回应就直接用本地副本启动。
* **升级只换代码、不重新下载模型**:设置 → *App & offline* 显示当前版本(`v版本 · commit · 构建时间`),有 *Check for updates* / *Update now* / *Repair app code*。检查更新会让 Service Worker 先把新版 `index.html` + 新的带 hash 的 JS/CSS(约 1–2 MB)**完整下载进 shell 缓存**,下载完整后才切换 `index.html`(不会出现装到一半的状态),并多保留上一代的资源,所以还停在旧版的标签页仍能懒加载。打开应用、回到前台、以及常驻时每 20 分钟都会自动检查;有新版时弹出 *Update* 提示、⚙ 上出现小红点,升级后弹一次 “Updated to …(模型保持、未重新下载)”。Service Worker 只会创建/删除 `legit-shell-*` 与 `legit-wasm-*` 缓存,**从不打开模型缓存**(`legit-dit-litert-v1` / `legit-dit-meta-v1`,按 manifest 的 sha256 存放),所以升级前后已保存的模型原样保留。*Repair app code* 清掉并重下应用代码(同样保留模型),用于卡在旧版/损坏的安装。
> 诚实声明:这条升级路径在沙箱里只做了类型检查与构建;沙箱的 Chromium 缺系统库(libnspr4 等,无 root 装不了),**没有在真实浏览器里跑过升级流程**,请部署后用“先装旧版 → 再部署 → Settings → Check for updates”实测一次。
* **无尽流不再有超分**:点开图片只做 8 步重生成(同 seed),这就是最终图,保存为无损 PNG。

```bash
# PWA 与手机端交互的无头 Chromium 测试(不需要模型;ASSET_DIR 里放 manifest.json + attributes.json)
cd web && npm run build && ASSET_DIR=/path/to/release-files node scripts/serve-local.mjs &
PW_DIR=/path/with/playwright-core node scripts/pwa-test.mjs            # SW 安装、壳缓存、断网重载、manifest/图标
PW_DIR=... node scripts/mobile-viewer-test.mjs                          # 390×844 触屏:打开/滑动/返回键/Studio,URL 跟随标签
```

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
PW_DIR=/path/with/playwright-core node scripts/browser-test.mjs --backend webgpu --precision fp32 --variant maskrefine --mask [--decoder taef2|vae]
# 只测解码器:--decoder-only [--latent-file l.f32 --ref-file ref.f32]  (打印 fullyAccelerated 和与参考的误差)
```

> 软件 WebGPU 很慢(DiT ≈ 12 s/步,VAE ≈ 3 min,且约需 4–5 GB 内存+swap);真机 GPU 上是显存而不是主机内存。**fp16 没法在软件 WebGPU 上验证**(SwiftShader 没有 `shader-f16`),真机上若 fp16 出问题,界面会自动提示并切到 fp32。
>
> ⚠️ 已知坑:适配器**没有** `shader-f16` 时,LiteRT.js 的 `precision: "fp16"` 仍会生成含 `f16` 类型的 WGSL → 着色器编译失败,但**不抛异常**,模型静默输出全零(最终是一张纯灰图)。demo 现在在这种适配器上强制 fp32,并对 WebGPU 输出做"常量输出"检查,不会再静默出垃圾图。

## 范围

转换 **mask-refine CFG 8**、**original CFG 8**、**original CFG 4(feed 模式)**、VAE 和 TAEF2。teacher 不在范围内;转换器直接从 checkpoint 张量形状推断结构,同结构的其他学生权重理论上可直接用。

## License

脚本:Apache-2.0。模型权重沿用上游许可(Legit-DiT;VAE 来自 FLUX.2 klein 4B,Apache-2.0)。


## Endless feed: evolving poses + "For you"

**Evolving poses (mask-guided feed).** The feed no longer draws from one fixed pose pool. `web/src/lib/posestream.ts` defines an endless,
deterministic stream of pose entries (6 preset poses × camera views × seeded variations). A card at position *i* only draws from a sliding
window of that stream: a new entry joins every 6 cards, 8 are alive at a time, newer ones are favoured, the oldest retire – so the further
you scroll, the more (new) poses you see and the early ones never come back. Silhouettes of upcoming entries are pre-rendered in idle time,
new cards are appended a couple at a time (no hiccup), the silhouette cache is capped.

**For you (on-device personalisation).** Long-press a card (right-click on desktop, hover ♥ / 👎 buttons) or open it and tap 👍 / 👎 (keys `L` / `D`).
`web/src/lib/foryou.ts` learns a logistic model over single attributes *and pairs of key attributes* (colour × shoe, style × hosiery,
pose × shoe …) from the rating history (saved in `localStorage`, never uploaded; opening a card for 2 s is a weak like). Every new card is
chosen among 36 candidates – fresh random ones and block-wise crossovers/mutations of liked cards – by `p(like) + novelty − repeat penalty`
with a softmax draw and an exploration rate that shrinks with ratings. Cards that have not started generating are redrawn after each rating.
🎯 Taste (feed bar / Settings) shows the learned likes / dislikes and can reset the model.

Checks: `node web/scripts/foryou-sim.mjs` (offline: pose-window turnover; simulated user whose like-rate goes 8 % → ~77 %) and
`web/scripts/foryou-ui-test.mjs` (headless Chromium, desktop + touch: long-press menu, viewer buttons, redraw, scrolling).
