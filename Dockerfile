FROM vllm/vllm-openai:latest

# cairosvg needs cairo + pango + gdk-pixbuf system libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        libcairo2 libpango-1.0-0 libpangocairo-1.0-0 libgdk-pixbuf-2.0-0 \
        libffi8 shared-mime-info git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        cairosvg==2.7.1 \
        lxml==5.3.0 \
        Pillow \
        open_clip_torch==2.29.0 \
        "git+https://github.com/huggingface/transformers.git@main"

WORKDIR /work
ENTRYPOINT []
CMD ["/bin/bash"]
