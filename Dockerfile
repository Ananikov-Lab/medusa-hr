FROM ubuntu:latest


RUN apt update --yes
RUN apt install wget bzip2 ca-certificates libglib2.0-0 libxext6 libsm6 libxrender1 --yes
RUN apt install git mercurial subversion --yes


RUN wget https://repo.continuum.io/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
RUN bash ~/miniconda.sh -b -p /miniconda

ENV PATH=/miniconda/bin:${PATH}

RUN conda update conda --yes
RUN conda config --add channels conda-forge

COPY . /src
WORKDIR /src

RUN conda env create -f environment.yml
RUN conda init bash
RUN echo "conda activate flask_medusa" > ~/.bashrc


WORKDIR /src/web_gui
ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "flask_medusa", "python", "run.py"]
