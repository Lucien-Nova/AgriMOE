# Data availability

AgriMoE source code does not include datasets, model weights, image archives, or derived caches. Obtain data from the dataset owners, follow their terms, and prepare the directory structures and manifests required by the loaders.

## Stage-1 representation learning

- **BigEarthNet-S2**: dataset information and access are maintained at [bigearth.net](https://bigearth.net/). The source data, metadata, and associated Copernicus imagery must be obtained under the dataset's and source imagery's terms.
- **WHU-Hi LongKou**: obtain the hyperspectral data from the [RSIDEA/WHU-Hi resource page](http://rsidea.whu.edu.cn/resource_WHUHi_sharing.htm). The dataset owners specify academic-use conditions and required citations.

## Agricultural VQA training

- **PlantExpertVQA**: [Hugging Face dataset page](https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA). Its dataset card identifies CC BY 4.0. Verify image and annotation attribution requirements before redistribution.
- **CDDM**: the loader expects the authors' CDDM image archive and LLaVA-style annotations. A canonical public download endpoint is not identified by the project source material. Request access from the authors of [the CDDM paper](https://arxiv.org/abs/2601.05143) and follow the terms they provide.

## Model weights and source code

- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [DOFA source repository](https://github.com/zhu-xlab/DOFA)
- [DOFA pretrained checkpoint repository](https://huggingface.co/zhu-xlab/DOFA)

The model weights and source repositories have separate licenses. Download them from their maintainers and comply with their terms. Do not commit downloaded weights or dataset assets to this repository.
