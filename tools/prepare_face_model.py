"""Download the AdaFace face model and prepare it for the engine (about 260 MB).

    .\\venv\\Scripts\\python.exe tools\\prepare_face_model.py [model.safetensors]

Needs the packages safetensors and onnx. Without this file the engine uses ArcFace. At
the next engine start everybody is enrolled again from their saved photos. The model was
trained on WebFace12M, which is for research use only.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import hashlib
import tempfile
import urllib.request

import config

URL = ('https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m/resolve/'
       '54f602a0737bd1ee4a4e7e9fd089a485f397fefd/model.safetensors')
SHA256 = '2ea535a43877bd3de8091903935c783ce335be66a9f8917fae9a7a18ae4bbf56'


def network():
    from torch import nn

    class Block(nn.Module):
        def __init__(self, inside, outside, stride):
            super().__init__()
            self.shortcut_layer = nn.MaxPool2d(1, stride) if inside == outside else nn.Sequential(
                nn.Conv2d(inside, outside, 1, stride, bias=False), nn.BatchNorm2d(outside))
            self.res_layer = nn.Sequential(
                nn.BatchNorm2d(inside), nn.Conv2d(inside, outside, 3, 1, 1, bias=False),
                nn.BatchNorm2d(outside), nn.PReLU(outside),
                nn.Conv2d(outside, outside, 3, stride, 1, bias=False), nn.BatchNorm2d(outside))

        def forward(self, x):
            return self.res_layer(x) + self.shortcut_layer(x)

    class IR101(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layer = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64))
            blocks = []
            for inside, outside, count in ((64, 64, 3), (64, 128, 13), (128, 256, 30), (256, 512, 3)):
                blocks += [Block(inside, outside, 2)] + [Block(outside, outside, 1) for _ in range(count - 1)]
            self.body = nn.Sequential(*blocks)
            self.output_layer = nn.Sequential(nn.BatchNorm2d(512), nn.Dropout(0.4), nn.Flatten(),
                                              nn.Linear(512 * 49, 512), nn.BatchNorm1d(512, affine=False))

        def forward(self, x):
            return self.output_layer(self.body(self.input_layer(x)))

    return IR101()


def convert(weights_path, destination):
    import numpy as np
    import onnxruntime
    import torch
    from safetensors.torch import load_file

    model = network()
    model.load_state_dict({k.split('net.', 1)[-1]: v for k, v in load_file(weights_path).items()})
    model.eval()
    temporary = destination + '.part'
    torch.onnx.export(model, torch.zeros(2, 3, 112, 112), temporary, input_names=['data'], output_names=['embedding'],
                      dynamic_axes={'data': {0: 'n'}, 'embedding': {0: 'n'}}, opset_version=17)
    sample = np.random.rand(2, 3, 112, 112).astype(np.float32) * 2 - 1
    session = onnxruntime.InferenceSession(temporary, providers=['CPUExecutionProvider'])
    with torch.no_grad():
        difference = np.abs(session.run(None, {'data': sample})[0] - model(torch.from_numpy(sample)).numpy()).max()
    del session
    if difference > 0.01:
        os.remove(temporary)
        raise RuntimeError(f'The converted model gives other results (difference {difference:.3f}).')
    os.replace(temporary, destination)


def main():
    destination = os.path.join(config.DATA_DIR, 'models', 'face_adaface_ir101.onnx')
    if os.path.isfile(destination):
        print('Already present:', destination)
        return
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(folder, 'model.safetensors')
        if len(sys.argv) < 2:
            print('Downloading about 260 MB ...')
            urllib.request.urlretrieve(URL, path)
        digest = hashlib.sha256()
        with open(path, 'rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != SHA256:
            raise SystemExit('The file is not the expected one (checksum differs).')
        convert(path, destination)
    print('Ready:', destination)


if __name__ == '__main__':
    main()
