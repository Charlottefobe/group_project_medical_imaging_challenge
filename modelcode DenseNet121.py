def __init__(self):
        super().__init__()

        # Pretrained DenseNet121
        self.backbone = densenet121(
            weights=DenseNet121_Weights.DEFAULT
        )

        # Aantal input features van de classifier
        num_features = self.backbone.classifier.in_features

        # Nieuwe classifier voor binaire output
        self.backbone.classifier = nn.Linear(
            num_features,
            1
        )
