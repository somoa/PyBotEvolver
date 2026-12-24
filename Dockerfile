# The Swarm Lab web app (docs/web.md):
#   docker build -t swarm-lab .
#   docker run -p 8000:8000 -v swarm-runs:/data swarm-lab
FROM python:3.12-slim
# the CPU build of PyTorch, much smaller than the default one
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX}
WORKDIR /app
COPY pyproject.toml README.md ./
COPY pybotevolver pybotevolver
RUN pip install --no-cache-dir -e '.[viewer]' \
    && useradd --create-home lab && mkdir /data && chown -R lab /app /data
USER lab
# compile the simulator now, so that the app starts quickly
RUN python -c "from pybotevolver.web.server import App; from pybotevolver.web.runs import RunManager; App(RunManager('/tmp/warm')).warm_up()"
EXPOSE 8000
CMD ["pybotevolver", "web", "--host", "0.0.0.0", "--data", "/data", "--no-browser"]
