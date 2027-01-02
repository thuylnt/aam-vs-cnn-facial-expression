#!/bin/bash
set -e
E="$HOME/aam-cnn-gpu"; mkdir -p "$E"
cat > "$E/env.sh" <<'EOS'
E="$HOME/aam-cnn-gpu"
export UV_CACHE_DIR="$E/uv-cache" UV_PYTHON_INSTALL_DIR="$E/python" UV_PYTHON_BIN_DIR="$E/python-bin"
export UV_PYTHON_PREFERENCE=only-managed KERAS_HOME="$E/keras" KAGGLEHUB_CACHE="$E/kagglehub"
export PATH="$E/uv:$PATH" TF_CPP_MIN_LOG_LEVEL=2
EOS
source "$E/env.sh"
if [ ! -x "$E/uv/uv" ]; then curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$E/uv" UV_NO_MODIFY_PATH=1 sh; fi
uv --version
uv python install 3.12
[ -d "$E/.venv" ] || uv venv "$E/.venv" --python 3.12
source "$E/.venv/bin/activate"
uv pip install "tensorflow[and-cuda]" keras keras-hub "numpy<2.6" opencv-python-headless scikit-learn pandas matplotlib
python -c "import tensorflow as tf, keras; print('TF', tf.__version__, 'Keras', keras.__version__); print(tf.config.list_physical_devices('GPU'))"
