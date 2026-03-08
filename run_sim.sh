#!/usr/bin/env bash

set -euo pipefail
uv sync
uv run python src/chitchat/cc.py