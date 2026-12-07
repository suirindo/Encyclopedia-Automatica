## Create variation without changing the question

Data augmentation creates new examples from existing training examples. For an image classifier that recognizes dogs, a small crop can vary the framing while keeping the label, provided it leaves the dog visible. The same crop does not work in a detection task unless the bounding box is cropped and moved along with the image. A transform is appropriate only if the resulting input and target still make sense together.

The [TensorFlow image augmentation tutorial](https://www.tensorflow.org/tutorials/images/data_augmentation) shows how to sample transformations during training rather than storing a second copy of every image. Not all methods leave the target fixed: [mixup](https://arxiv.org/abs/1710.09412) interpolates between two inputs and between their targets with the same weight. In a two-class problem, mixing one quarter of an example from class A with three quarters from class B gives a soft target of 0.25 for A and 0.75 for B.

## Split first, then augment

Set aside validation and test examples before generating variants. Otherwise, a crop or rotation of a training image can land in the test set and make the model look better at recognizing genuinely unseen images than it is. When records share a source (for example, frames from one video), keep the whole source in one split. This is a special case of the [split-first rule for avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html). Apply any ordinary inference-time preprocessing consistently, but keep random training augmentation out of the evaluation set.

## Decide whether it helped

Inspect transformed examples and their targets before a full training run. A horizontal flip might be harmless for some animal photos but would be wrong for a classifier distinguishing left-turn from right-turn signs if the label stayed fixed. Compare the augmented run against a run without augmentation on the same unchanged validation split. Check slices that matter, such as low-light photos, not just the headline average. Augmentation can reduce [overfitting](entry:overfitting) to incidental details, but creating many variants of the same inputs is not a substitute for collecting examples of conditions missing from the original data.
