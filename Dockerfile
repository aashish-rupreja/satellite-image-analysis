FROM python:3.14.3-trixie
WORKDIR /opt/project
RUN pip install rasterio numpy matplotlib
COPY . .
