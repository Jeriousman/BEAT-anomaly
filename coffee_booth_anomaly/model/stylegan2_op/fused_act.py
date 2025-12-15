"""
    Refer to https://github.com/rosinality/stylegan2-pytorch/blob/master/op/fused_act.py
"""
import os
import torch
from torch import nn
from torch.autograd import Function
# from torch.utils.cpp_extension import load


module_path = os.path.dirname(__file__)

#(수정)
# fused = load(
#     "fused",
#     sources=[
#         os.path.join(module_path, "fused_bias_act.cpp"),
#         os.path.join(module_path, "fused_bias_act_kernel.cu"),
#     ],
# )

# class FusedLeakyReLUFunctionBackward(Function):
#     @staticmethod
#     def forward(ctx, grad_output, out, negative_slope, scale):
#         ctx.save_for_backward(out)
#         ctx.negative_slope = negative_slope
#         ctx.scale = scale

#         empty = grad_output.new_empty(0)

#         grad_input = fused.fused_bias_act(
#             grad_output, empty, out, 3, 1, negative_slope, scale
#         )

#         dim = [0]

#         if grad_input.ndim > 2:
#             dim += list(range(2, grad_input.ndim))

#         grad_bias = grad_input.sum(dim).detach()

#         return grad_input, grad_bias

#     @staticmethod
#     def backward(ctx, gradgrad_input, gradgrad_bias):
#         (out,) = ctx.saved_tensors
#         gradgrad_out = fused.fused_bias_act(
#             gradgrad_input, gradgrad_bias, out, 3, 1, ctx.negative_slope, ctx.scale
#         )

#         return gradgrad_out, None, None, None

# class FusedLeakyReLUFunction(Function):
#     @staticmethod
#     def forward(ctx, input, bias, negative_slope, scale):
#         empty = input.new_empty(0)
#         out = fused.fused_bias_act(input, bias, empty, 3, 0, negative_slope, scale)
#         ctx.save_for_backward(out)
#         ctx.negative_slope = negative_slope
#         ctx.scale = scale

#         return out

#     @staticmethod
#     def backward(ctx, grad_output):
#         (out,) = ctx.saved_tensors

#         grad_input, grad_bias = FusedLeakyReLUFunctionBackward.apply(
#             grad_output, out, ctx.negative_slope, ctx.scale
#         )

#         return grad_input, grad_bias, None, None

# class FusedLeakyReLU(nn.Module):
#     def __init__(self, channel, negative_slope=0.2, scale=2 ** 0.5):
#         super().__init__()

#         self.bias = nn.Parameter(torch.zeros(channel))
#         self.negative_slope = negative_slope
#         self.scale = scale

#     def forward(self, input):
#         return fused_leaky_relu(input, self.bias, self.negative_slope, self.scale)

# def fused_leaky_relu(input, bias, negative_slope=0.2, scale=2 ** 0.5):
#     return FusedLeakyReLUFunction.apply(input, bias, negative_slope, scale)




# GPU 기반 `fused` 모듈을 제거하고 CPU 전용 연산을 사용
fused = None  # GPU 전용 모듈 사용 불가

class FusedLeakyReLUFunctionBackward(Function):
    @staticmethod
    def forward(ctx, grad_output, out, negative_slope, scale):
        ctx.save_for_backward(out)
        ctx.negative_slope = negative_slope
        ctx.scale = scale

        # CPU 환경에서 backward 연산 수행
        grad_input = grad_output.clone()
        grad_input[out < 0] *= negative_slope  # 음수 부분에 slope 적용
        grad_bias = grad_input.sum(dim=(0, 2, 3), keepdim=False)  # bias에 대한 gradient 계산

        return grad_input * scale, grad_bias

    @staticmethod
    def backward(ctx, gradgrad_input, gradgrad_bias):
        # CPU 환경에서는 2차 도함수 연산을 수행하지 않음
        raise NotImplementedError("Backward of backward is not implemented for CPU")


class FusedLeakyReLUFunction(Function):
    @staticmethod
    def forward(ctx, input, bias, negative_slope, scale):
        ctx.save_for_backward(input)
        ctx.negative_slope = negative_slope
        ctx.scale = scale

        # CPU 환경에서 Leaky ReLU 수행
        if bias is not None:
            input = input + bias.view(1, -1, 1, 1)  # bias broadcast
        out = torch.nn.functional.leaky_relu(input, negative_slope=negative_slope) * scale

        return out

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors

        grad_input, grad_bias = FusedLeakyReLUFunctionBackward.apply(
            grad_output, input, ctx.negative_slope, ctx.scale
        )

        return grad_input, grad_bias, None, None


class FusedLeakyReLU(nn.Module):
    def __init__(self, channel, negative_slope=0.2, scale=2 ** 0.5):
        super().__init__()

        self.bias = nn.Parameter(torch.zeros(channel))  # bias 초기화
        self.negative_slope = negative_slope
        self.scale = scale

    def forward(self, input):
        return fused_leaky_relu(input, self.bias, self.negative_slope, self.scale)


def fused_leaky_relu(input, bias, negative_slope=0.2, scale=2 ** 0.5):
    # CPU 전용 연산으로 Leaky ReLU 함수 호출
    return FusedLeakyReLUFunction.apply(input, bias, negative_slope, scale)
