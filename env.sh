# source this file: keeps uv, its cache and its Python inside Worksheet/.tools
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="$W/.tools/uv-cache"
export UV_PYTHON_INSTALL_DIR="$W/.tools/python"
export UV_PYTHON_PREFERENCE=only-managed
export PATH="$W/.tools/uv:$PATH"
export UV_PYTHON_BIN_DIR="$W/.tools/python-bin"
export KERAS_HOME="$W/.tools/keras"
