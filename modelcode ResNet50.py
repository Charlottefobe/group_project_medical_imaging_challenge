def __init__(self):


 super().__init__()


 # TODO: Define a small CNN or adapt a torchvision backbone.
 self.backbone = resnet50(weights=ResNet50_Weights.DEFAULT)


 num_features = self.backbone.fc.in_features


 # TODO: Define a classification head with one output per image.
 self.backbone.fc = nn.Linear(num_features, 1)