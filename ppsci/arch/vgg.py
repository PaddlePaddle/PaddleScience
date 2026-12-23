from typing import Optional

import paddle
import paddle.nn as nn

from ppsci.arch import base

VGG_CONFIGS = {
    "vgg11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "vgg13": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "vgg16": [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        "M",
    ],
    "vgg19": [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        512,
        "M",
    ],
}


class VGG(base.Arch):
    def __init__(
        self,
        in_channel=1,
        num_classes=2,
        config="vgg16",
        input_keys=None,
        output_keys=None,
        input_length: Optional[int] = None,
    ):
        super().__init__()
        self.input_keys = input_keys or ["x"]
        self.output_keys = output_keys or ["logits"]
        cfg = VGG_CONFIGS[config]
        self.features = self._make_layers(cfg, in_channel)
        self._init_weights(self.features)
        self.num_classes = num_classes
        self.classifier = None
        if input_length is not None:
            length = input_length
            last_c = in_channel
            for v in cfg:
                if v == "M":
                    length //= 2
                else:
                    last_c = v
            if length <= 0:
                raise ValueError(
                    f"input_length ({input_length}) is too small for config '{config}', "
                    f"resulting in non-positive feature length ({length})."
                )
            self.classifier = self._build_classifier(last_c * length)

    def _make_layers(self, cfg, in_channel):
        layers = []
        for v in cfg:
            if v == "M":
                layers += [nn.MaxPool1D(kernel_size=2, stride=2), nn.Dropout(0.5)]
            else:
                layers += [
                    nn.Conv1D(in_channel, v, kernel_size=3, padding=1),
                    nn.BatchNorm1D(v, momentum=0.1, epsilon=1e-5),
                    nn.ReLU(),
                ]
                in_channel = v
        return nn.Sequential(*layers)

    def _build_classifier(self, in_features: int) -> nn.Sequential:
        classifier = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, self.num_classes),
        )
        self._init_weights(classifier)
        return classifier

    def _init_weights(self, module: nn.Layer) -> None:
        for m in module.sublayers(include_self=True):
            if isinstance(m, (nn.Conv1D, nn.Linear)):
                nn.initializer.XavierUniform()(m.weight)
                if m.bias is not None:
                    nn.initializer.Constant(0.0)(m.bias)

    def forward(self, x, only_fc=False, only_feat=False, **kwargs):
        if isinstance(x, dict):
            x = x[self.input_keys[0]]
        if only_fc and self.classifier is not None:
            return self.classifier(x)
        x = self.features(x)
        x = paddle.flatten(x, 1)
        if self.classifier is None:
            self.classifier = self._build_classifier(x.shape[1])
        if only_feat:
            return x
        out = self.classifier(x)
        result_dict = {self.output_keys[0]: out, "feat": x}
        return result_dict

    def no_weight_decay(self):
        bn_param_names = set()
        for layer_name, layer in self.named_sublayers():
            if isinstance(layer, nn.BatchNorm1D):
                for param_name, _ in layer.named_parameters():
                    bn_param_names.add(f"{layer_name}.{param_name}")
        return [
            n for n, _ in self.named_parameters() if n in bn_param_names or "bias" in n
        ]
