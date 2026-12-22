import importlib
import os
import sys

# flake8: noqa
backend = os.getenv("KERAS_BACKEND", "tensorflow")
if backend == "torch":
    from . import configs
    from .core.hyperparameter_optimization import (
        PQConfig,
        ap_config,
        autosparse_config,
        cs_config,
        dst_config,
        fitcompress_config,
        load_from_dictionary,
        load_from_file,
        mdmm_config,
        mdmm_fpga_config,
        mdmm_paca_config,
        pdp_config,
        wanda_config,
    )
    from .core import preset_configs
    from .core.torch import (
        activations,
        layers,
        optimizers,
        pruning_methods,
        quantizer,
        tracing,
    )
    from .core.torch.layers import (
        add_compression_layers,
        apply_final_compression,
        get_ebops,
        get_layer_keep_ratio,
        get_model_losses,
        post_training_prune,
    )
    from .core.torch.onnx import convert_to_onnx
    from .core.torch.tracing import check_quantization, print_quantization_check
    from .core.torch.train import train_model

    _forwards = ["activations", "layers", "quantizer", "optimizers", "tracing"]

    for name in _forwards:
        mod = importlib.import_module(f".core.torch.{name}", package="pquant")
        sys.modules[f"{__name__}.{name}"] = mod
        setattr(sys.modules[__name__], name, mod)

    _forwards.append("train_model")
    _forwards.append("add_compression_layers")
    _forwards.append("configs")
    _forwards.append("get_layer_keep_ratio")
    _forwards.append("get_model_losses")
    _forwards.append("pruning_methods")
    _forwards.append("post_training_prune")
    _forwards.append("ap_config")
    _forwards.append("autosparse_config")
    _forwards.append("cs_config")
    _forwards.append("dst_config")
    _forwards.append("mdmm_config")
    _forwards.append("mdmm_fpga_config")
    _forwards.append("mdmm_paca_config")
    _forwards.append("pdp_config")
    _forwards.append("wanda_config")
    sys.modules[f"{__name__}.preset_configs"] = preset_configs
    _forwards.append("preset_configs")
    _forwards.append("fitcompress_config")
    _forwards.append("load_from_file")
    _forwards.append("load_from_dictionary")
    _forwards.append("get_ebops")
    _forwards.append("check_quantization")
    _forwards.append("print_quantization_check")
    _forwards.append("PQConfig")
    _forwards.append("convert_to_onnx")
    __all__ = _forwards

else:
    from . import configs
    from .core.hyperparameter_optimization import (
        PQConfig,
        ap_config,
        autosparse_config,
        cs_config,
        dst_config,
        load_from_dictionary,
        load_from_file,
        mdmm_config,
        mdmm_fpga_config,
        mdmm_paca_config,
        pdp_config,
        wanda_config,
    )
    from .core import preset_configs
    from .core.keras import activations, layers, pruning_methods, quantizer
    from .core.keras.layers import (
        add_compression_layers,
        apply_final_compression,
        get_ebops,
        get_layer_keep_ratio,
        get_model_losses,
        post_training_prune,
    )
    from .core.keras.onnx import convert_to_onnx
    from .core.keras.train import train_model

    _forwards = ["activations", "layers", "quantizer"]

    for name in _forwards:
        mod = importlib.import_module(f".core.keras.{name}", package="pquant")
        sys.modules[f"{__name__}.{name}"] = mod
        setattr(sys.modules[__name__], name, mod)

    _forwards.append("train_model")
    _forwards.append("add_compression_layers")
    _forwards.append("configs")
    _forwards.append("get_layer_keep_ratio")
    _forwards.append("get_model_losses")
    _forwards.append("pruning_methods")
    _forwards.append("post_training_prune")
    _forwards.append("ap_config")
    _forwards.append("autosparse_config")
    _forwards.append("cs_config")
    _forwards.append("dst_config")
    _forwards.append("mdmm_config")
    _forwards.append("mdmm_fpga_config")
    _forwards.append("mdmm_paca_config")
    _forwards.append("pdp_config")
    _forwards.append("wanda_config")
    sys.modules[f"{__name__}.preset_configs"] = preset_configs
    _forwards.append("preset_configs")
    _forwards.append("load_from_file")
    _forwards.append("load_from_dictionary")
    _forwards.append("PQConfig")
    _forwards.append("convert_to_onnx")
    __all__ = _forwards
