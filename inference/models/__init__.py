def get_network(network_name):
    network_name = network_name.lower()
    # Original GR-ConvNet
    if network_name == 'grconvnet':
        from .grconvnet import GenerativeResnet
        return GenerativeResnet
    # Configurable GR-ConvNet with multiple dropouts
    elif network_name == 'grconvnet2':
        from .grconvnet2 import GenerativeResnet
        return GenerativeResnet
    # Configurable GR-ConvNet with dropout at the end
    elif network_name == 'grconvnet3':
        from .grconvnet3 import GenerativeResnet
        return GenerativeResnet
    # Inverted GR-ConvNet
    elif network_name == 'grconvnet4':
        from .grconvnet4 import GenerativeResnet
        return GenerativeResnet
    elif network_name=='senet':
        from .senetgrasp import SEResUNet
        return SEResUNet
    elif network_name=='canet':
        from .canetgrasp import CARepUNet
        return CARepUNet
    elif network_name=='parcnet':
        from .parcnetgrasp import CAParCUNet
        return CAParCUNet
    elif network_name == 'caparc_encoder':  # 给它起个名字，比如 caparc_encoder
        # 注意：这里的文件名 (.caparc_encoder) 必须和你新建的文件名一致
        # 类名 (CAParC_Encoder) 必须和你代码里的 class 定义一致
        from .caparc_enconder import CAParC_Encoder
        return CAParC_Encoder
    elif network_name == 'coordnet':
        from .coordnetgrasp import CoordResUNet
        return CoordResUNet
    elif network_name == 'coordnet_ablate_v1':
        from .coordnet_ablation import CoordResUNetAblationV1
        return CoordResUNetAblationV1
    elif network_name == 'coordnet_ablate_v2':
        from .coordnet_ablation import CoordResUNetAblationV2
        return CoordResUNetAblationV2
    elif network_name == 'coordnet_ablate_v3':
        from .coordnet_ablation import CoordResUNetAblationV3
        return CoordResUNetAblationV3
    elif network_name == 'coordnet_ablate_v4':
        from .coordnetgrasp import CoordResUNet
        return CoordResUNet
    else:
        raise NotImplementedError('Network {} is not implemented'.format(network_name))
