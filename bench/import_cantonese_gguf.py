"""Import Qwen3-ASR GGUF tensors into the native runtime's BF16 format."""

import argparse
import json
import shutil
from pathlib import Path

import gguf
import numpy as np

from prepare_int8_model import write_safetensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf-dir', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    maps = [gguf.get_tensor_name_map(architecture, 32) for architecture in (gguf.MODEL_ARCH.QWEN3VL, gguf.MODEL_ARCH.MMPROJ)]
    readers = [gguf.GGUFReader(path) for path in sorted(args.gguf_dir.glob('Qwen*gguf'))]
    tensors = {tensor.name: tensor for reader in readers for tensor in reader.tensors}
    output = []
    consumed = set()
    for path in sorted(args.reference_dir.glob('model-*.safetensors')):
        with path.open('rb') as handle:
            header = json.loads(handle.read(int.from_bytes(handle.read(8), 'little')))
        for name, metadata in header.items():
            if name == '__metadata__':
                continue
            mapped = [mapping.get_name(name.removeprefix('thinker.'), try_suffixes=('.weight', '.bias')) for mapping in maps]
            matches = [key for key in mapped if key in tensors]
            if name == 'thinker.lm_head.weight' and not matches:
                matches = ['token_embd.weight']
            if len(matches) != 1:
                raise ValueError(f'Expected one mapping for {name}: {matches}')
            key = matches[0]
            tensor = tensors[key]
            values = gguf.dequantize(tensor.data, tensor.tensor_type).reshape(metadata['shape']).astype(np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f'Nonfinite tensor: {name}')
            bits = values.view(np.uint32)
            rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
            output.append((name, 'BF16', rounded, metadata['shape']))
            consumed.add(key)
            print(name, flush=True)
    remaining = set(tensors) - consumed - {'a.position_embd.weight'}
    if remaining:
        raise ValueError(f'Unconsumed tensors: {sorted(remaining)}')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_safetensors(str(args.output_dir / 'model.safetensors'), output)
    for name in ('vocab.json', 'merges.txt', 'config.json'):
        shutil.copy2(args.reference_dir / name, args.output_dir / name)
    (args.output_dir / 'import.json').write_text(json.dumps({'tensor_count': len(output), 'gguf_dir': str(args.gguf_dir), 'reference_dir': str(args.reference_dir)}, indent=2))


if __name__ == '__main__':
    main()
