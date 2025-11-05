####################################################################
# based on https://github.com/rishikksh20/ResUnet/tree/master/core #
####################################################################

from collections import OrderedDict
import torch
import torch.nn as nn
from typing import List


class ConvBlock(nn.Module):
    """
    Performs two convolutions with padding, normalization and activations. The block to 
    be used in the encoding steps of a UNet architecture.
    Conv -> Norm -> ReLU -> Conv -> Norm -> ReLU -> (Dropout)
    """
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int=3,
            padding: int=0,
            stride: int=1,
            dilation: int=1,
            name: str='',
            use_padding: str='reflection_pad2d',
            use_relu: str='prelu',
            use_norm: str='batch_norm',
            use_dropout: float=0.0
        ):
        """ Initializes the EncoderBlock with specified parameters. 
        
        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            kernel_size (int): Size of the convolutional kernel.
            padding (int): Padding size for the convolutional layers.
            stride (int): Stride for the convolutional layers.
            dilation (int): Dilation for the convolutional layers.
            name (str): Prefix name for the layers in the block.
            use_padding (str): Type of padding to use: 'reflection_pad2d' | 'zero_pad2d' | 'same'.
            use_relu (str): Type of activation to use: 'prelu' | 'relu'.
            use_norm (str): Type of normalization to use: 'batch_norm' | 'instance_norm' | 'layer_norm' | 'none'.
            use_dropout (float): Dropout probability (0.0 means no dropout).
        """
        super().__init__()

        pad_layers = self.get_padding_layers(use_padding=use_padding, kernel_size=kernel_size, num_layers=2) 
        conv_layes = self.get_conv_layers(
            in_channels=in_channels, 
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            dilation=dilation
        )
        relu_layers = self.get_relu_layers(use_relu=use_relu, num_layers=2)
        norm_layers = self.get_norm_layers(use_norm=use_norm, out_channels=out_channels, num_layers=2)
        dropout_layer = self.get_dropout_layer(use_dropout=use_dropout)
        
        block_layers = [
            (name + "pad1", pad_layers[0]),
            (name + "conv1", conv_layes[0]),
            (name + "norm1", norm_layers[0]),
            (name + "relu1", relu_layers[0]),
            (name + "pad2", pad_layers[1]),
            (name + "conv2", conv_layes[1]),
            (name + "norm2", norm_layers[1]),
            (name + "relu2", relu_layers[1]),
        ]
        if use_dropout > 0.0:
            block_layers.append((name + "dropout", dropout_layer))

        self.conv_block = nn.Sequential(OrderedDict(block_layers))


    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """ Forward pass through the EncoderBlock. """
        outputs = self.conv_block(inputs)
        return outputs
    
    def get_padding_layers(self, use_padding: str, kernel_size: int, num_layers: int=2) -> List[nn.Module]: 
        """ Defines the padding layers used in the encoding block. """
        padding_layers = []
        padding_amount = (kernel_size - 1) // 2 
        for _ in range(num_layers):
            if use_padding == 'reflection_pad2d':
                padding_layers.append(nn.ReflectionPad2d(padding=padding_amount)) 
            elif use_padding == 'zero_pad2d':
                padding_layers.append(nn.ZeroPad2d(padding=padding_amount)) 
            elif use_padding == 'same':
                padding_layers.append(nn.Identity())
            else:
                raise ValueError(f"Unsupported padding type: {use_padding}")
        return padding_layers
    
    def get_conv_layers(
            self, 
            in_channels: int, 
            out_channels: int,
            kernel_size: int, 
            padding: int,     
            stride: int,      
            dilation: int     
        ) -> List[nn.Module]:
        """ Defines the convolutional layers used in the encoding block. """
        conv_layers = [
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
                stride=stride,
                dilation=dilation
            ),
            nn.Conv2d(
                in_channels=out_channels, 
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
                stride=stride,
                dilation=dilation
            ),
        ]
        return conv_layers
    
    def get_relu_layers(self, use_relu: str, num_layers: int=2) -> List[nn.Module]:
        """ Defines the activation layers used in the encoding block. """
        relu_layers = []
        for _ in range(num_layers): 
            if use_relu == 'prelu':
                relu_layers.append(nn.PReLU())
            elif use_relu == 'relu':
                relu_layers.append(nn.ReLU(inplace=True))
            else:
                raise ValueError(f"Unsupported activation type: {use_relu}")
        return relu_layers
    
    def get_norm_layers(self, use_norm: str, out_channels: int, num_layers: int=2) -> List[nn.Module]:
        """ Defines the normalization layers used in the encoding block. """
        norm_layers = []
        for _ in range(num_layers): 
            if use_norm == 'batch_norm':
                norm_layers.append(nn.BatchNorm2d(out_channels))
            elif use_norm == 'instance_norm':
                norm_layers.append(nn.InstanceNorm2d(out_channels))
            elif use_norm == 'layer_norm':
                # LayerNorm is generally complex to use for intermediate feature maps
                # as it expects the full shape, using out_channels is a simplification.
                # Assuming this is the intended (though potentially limited) usage:
                norm_layers.append(nn.LayerNorm(out_channels))
            elif use_norm == 'none':
                norm_layers.append(nn.Identity())
            else:
                raise ValueError(f"Unsupported normalization type: {use_norm}")
        return norm_layers
    
    def get_dropout_layer(self, use_dropout: float) -> nn.Module:
        """ Defines the dropout layer used in the encoding block. """
        if use_dropout > 0.0: 
            dropout_layer = nn.Dropout(p=use_dropout)
        else:
            dropout_layer = nn.Identity() 
        return dropout_layer

class UNetStandard(nn.Module):
    """ A standard UNet architecture using ConvBlock for encoding and decoding. """
    def __init__(
            self, 
            in_channels: int = 3, 
            out_channels: int = 1, 
            features: int = 16
        ) -> None:
        """ Initializes the UNetStandard architecture. 
        
        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            features (int): Base number of features for the convolutional layers.
        """
        super(UNetStandard, self).__init__()

        # --- Encoding path --- #
        # Encoder block 1 
        self.encoder1 = ConvBlock(in_channels, features, name='enc1_')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder block 2 
        self.encoder2 = ConvBlock(features, features * 2, name='enc2_')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder block 3
        self.encoder3 = ConvBlock(features * 2, features * 4, name='enc3_')
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder block 4
        self.encoder4 = ConvBlock(features * 4, features * 8, name='enc4_')
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = ConvBlock(features * 8, features * 16, name="bottleneck")

        # --- Decoding path --- #
        # Decoder block 1
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = ConvBlock((features * 8) * 2, features * 8, name='dec4_')

        # Decoder block 2
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = ConvBlock((features * 4) * 2, features * 4, name='dec3_')

        # Decoder block 3
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = ConvBlock((features * 2) * 2, features * 2, name='dec2_')

        # Decoder block 4
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = ConvBlock(features * 2, features, name='dec1_')

        self.conv = nn.Conv2d(in_channels=features, out_channels=out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ Forward pass through the UNet architecture. 
        
        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W).

        Returns:
            torch.Tensor: Output tensor of shape (B, out_channels, H, W).
        """   
        # Encoding path
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        # Decoding path
        dec4 = self.upconv4(bottleneck)
        skip_con4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(skip_con4)
        
        dec3 = self.upconv3(dec4)
        skip_con3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(skip_con3)

        dec2 = self.upconv2(dec3)
        skip_con2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(skip_con2)

        dec1 = self.upconv1(dec2)
        skip_con1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(skip_con1)

        out = self.conv(dec1)
        return out

if __name__ == "__main__":
    unet = UNetStandard(in_channels=3, out_channels=1, features=16)
    print(unet)
