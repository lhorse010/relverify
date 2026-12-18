# Installation Instructions

These instructions cover the released code paths:

- RFailureForge data generation
- Guardian / InternVL offline fine-tuning and evaluation
- offline evaluation of baseline VLMs

## 1. Create the Python Environment

```bash
module load miniforge

conda create -n guardian python==3.10 -y
conda activate guardian

module load gcc/11.3.1
module load cuda/12.1.0

pip install --no-cache-dir torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install --no-cache-dir torch_scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.3.0+cu121.html

export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CPATH
export LD_LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
export PATH=$CUDA_HOME/bin:$PATH

pip install -U pip setuptools wheel packaging ninja
pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir -e .
```

If `flash_attn` does not install from `requirements.txt`, install it after CUDA is visible:

```bash
pip install --no-build-isolation flash_attn==2.5.9.post1
```

## 2. Create the Upgraded Transformers Environment

Most of the repository should run in `guardian`. It is pinned to
`transformers==4.41.2`, which matches the vendored InternVL training and
evaluation stack used for Guardian, InternVL2.5, and InternVL3-8B.

Some newer model paths need a separate environment with a newer Transformers
release. In particular, `s5b_add_planning_failures/build_planning_failures.py`
loads Mistral-Small-3.2 through `Mistral3ForConditionalGeneration`, which is not
available in Transformers 4.41.2. Use `guardian_transformers-upgraded` for that
planning-failure generation step and for InternVL3.5-style / newer checkpoint
evaluation paths.

Create it by cloning the base environment and upgrading only Transformers:

```bash
conda create -n guardian_transformers-upgraded --clone guardian -y
conda activate guardian_transformers-upgraded
pip install --no-cache-dir --upgrade transformers==4.56.1
```

Keep using `guardian` as the default unless a script or doc explicitly asks for
`guardian_transformers-upgraded`.

## 3. RLBench Data Generation Dependencies

RFailureForge stages that replay demonstrations or simulate perturbed trajectories require RLBench, PyRep, and CoppeliaSim. You can skip this section if you only use released datasets, fine-tune Guardian, or run offline VQA evaluation.

### Install CoppeliaSim

```bash
mkdir -p dependencies
cd dependencies

wget https://www.coppeliarobotics.com/files/V4_1_0/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz
tar -xvf CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz
cd CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
ln -s libcoppeliaSim.so libcoppeliaSim.so.1
cd ../..
```

Add the following to your shell startup file, adjusting the path if needed:

```bash
export COPPELIASIM_ROOT=$PWD/dependencies/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$COPPELIASIM_ROOT
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
```

### Install PyRep and RLBench

```bash
cd dependencies

git clone https://github.com/cshizhe/PyRep.git
cd PyRep
pip install -r requirements.txt
pip install .
cd ..

git clone https://github.com/rjgpinel/RLBench
cd RLBench
pip install -r requirements.txt
pip install .
cd ../..
```

On some clusters you may need to copy `crypt.h` into the active conda environment before building PyRep:

```bash
cp /usr/include/crypt.h "$CONDA_PREFIX/include/python3.10"
```

## 4. Download Models

Create a local model cache:

```bash
mkdir -p data/pretrained
cd data/pretrained
export HF_HUB_DISABLE_XET=1
```

Common models used by the data-generation and evaluation scripts:

```bash
huggingface-cli download openai/clip-vit-large-patch14-336 --repo-type model --local-dir ./clip-vit-large-patch14-336
huggingface-cli download openai/clip-vit-base-patch32 --repo-type model --local-dir ./clip-vit-base-patch32
huggingface-cli download sentence-transformers/all-MiniLM-L6-v2 --repo-type model --local-dir ./all-MiniLM-L6-v2
huggingface-cli download google/owlv2-large-patch14-ensemble --repo-type model --local-dir ./owlv2-large-patch14-ensemble
huggingface-cli download facebook/sam-vit-huge --repo-type model --local-dir ./sam-vit-huge
huggingface-cli download mistralai/Mistral-Small-3.2-24B-Instruct-2506 --repo-type model --local-dir ./Mistral-Small-3.2-24B-Instruct-2506
```

Guardian / InternVL checkpoints:

```bash
huggingface-cli download OpenGVLab/InternVL2_5-8B --repo-type model --local-dir ./InternVL2_5-8B
huggingface-cli download OpenGVLab/InternVL3-38B --repo-type model --local-dir ./InternVL3-38B
huggingface-cli download paulpacaud/guardian-thinking --repo-type model --local-dir ../failure_forge/models/guardian-thinking
```

## 5. InternVL Fine-Tuning Dependencies

```bash
cd InternVL
pip install --no-cache-dir peft==0.10.0
pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir transformers==4.41.2
pip install --no-cache-dir deepspeed==0.14.0
```

For InternVL3.5-style checkpoints, use `guardian_transformers-upgraded` instead
of changing the base `guardian` environment:

```bash
conda activate guardian_transformers-upgraded
```

## 6. External Baseline Dependencies

Some baseline evaluators call hosted APIs. Install their clients and set the relevant API keys in your environment:

```bash
pip install --no-cache-dir openai
```
