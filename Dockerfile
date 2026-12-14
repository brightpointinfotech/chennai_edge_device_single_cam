FROM nvcr.io/nvidia/deepstream:7.1-triton-multiarch

WORKDIR /workspace/gdd

RUN apt-get update && apt-get install -y 
python3-pip 
python3-opencv 
curl 
vim 
&& rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip3 install --no-cache-dir -r requirements.txt

COPY . /workspace/gdd

RUN chmod +x /workspace/gdd/scripts/start.sh

ENV PYTHONPATH=/workspace/gdd/app

CMD ["/workspace/gdd/scripts/start.sh"]

