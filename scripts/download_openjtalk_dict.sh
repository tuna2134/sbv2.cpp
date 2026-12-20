#!/usr/bin/env bash
set -euo pipefail

# The dictionary is not part of the open_jtalk source tree.  pyopenjtalk
# publishes a ready-to-use UTF-8 dictionary built from the same sources.
DEST="${1:-data}"
URL="https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz"

mkdir -p "$DEST"
curl -L "$URL" -o "$DEST/open_jtalk_dic_utf_8-1.11.tar.gz"
tar -xzf "$DEST/open_jtalk_dic_utf_8-1.11.tar.gz" -C "$DEST"
rm -f "$DEST/open_jtalk_dic_utf_8-1.11.tar.gz"
echo "OpenJTalk dictionary: $DEST/open_jtalk_dic_utf_8-1.11"
