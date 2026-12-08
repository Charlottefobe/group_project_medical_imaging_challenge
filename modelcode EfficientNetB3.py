def __init__(self):

        super().__init__()

        # TODO: Define a small CNN or adapt a torchvision backbone.
        self.backbone = efficientnet_b3(
            weights=EfficientNet_B3_Weights.DEFAULT
        )

        # Aantal features van de classifier opvragen
        num_features = self.backbone.classifier[1].in_features

        # TODO: Define a classification head with one output per image.
        self.backbone.classifier[1] = nn.Linear(num_features, 1)