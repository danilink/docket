# The environment where the fine-tuning runs (lesson 10.3). PyTorch has no wheels for macOS on
# Intel with Python 3.13, so training runs in Linux, in this container, on the CPU. Docket itself
# does not depend on any of this.
FROM python:3.13-slim

RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir transformers==5.24.1 peft==0.22.0

ENV HF_HOME=/hf
WORKDIR /work
