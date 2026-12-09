Consider a text classifier that already understands common words and sentence patterns, but has never seen a repair shop’s categories. Training it on labeled repair requests can teach it to sort those requests without teaching it English again. Fine-tuning starts from an existing model’s learned settings and trains it further for a new task, domain, or desired behavior.

## How the second round of training works

A model’s parameters are numbers that determine how it turns an input into an output. Pretraining sets those numbers through a first round of training, often on a broad collection of examples. Fine-tuning starts from that checkpoint, a saved set of parameters, rather than from newly initialized values.

For a supervised task, the training examples pair an input with a desired output. The model predicts an answer, and a loss function measures how far the prediction is from the desired answer. For a neural network, [backpropagation](entry:backpropagation) calculates how a small change to each trainable parameter would affect that loss. A training method such as [gradient descent](entry:gradient-descent) uses those calculations to nudge the parameters in the direction of lower loss. Repeating the procedure on new batches can improve the predictions for that task.

The training rules decide which numbers can move. Full fine-tuning lets training update all the existing model weights. A parameter-efficient method may instead freeze the original weights, meaning it leaves them unchanged, and train a much smaller set of added weights. LoRA, or low-rank adaptation, uses a pair of small matrices to describe a restricted update to a larger matrix of weights. The fitted update can be merged into the base weights before use or kept alongside them.

## A worked example: sorting repair requests

Suppose a shop wants to route messages to either its electrical or mechanical queue. A new classifier can start with a general language model and a small output layer for those two labels. On a training request reading “the motor hums but the shaft does not turn,” it assigns scores to the two labels. If it gives mechanical a probability of 30% but the shop labeled the example mechanical, the training step nudges the weights to reduce the penalty for that answer. That update may improve this example without improving other examples, so the shop must test on unseen requests.

Before training, the shop holds back requests from some customers. It checks whether the adapted model labels those unseen messages better than a simple keyword rule or a prompt-only classifier based on the unadapted model. Testing on the original training messages alone would show how well the model fit examples it had seen, not whether it could help on the next request. The shop can also check the two queues separately so that good performance on the common queue does not hide poor performance on the rarer one.

## What does not count as fine-tuning?

Putting example repairs in a prompt, the text supplied to the model, can guide a language model without changing its weights. Retrieval-augmented generation, which supplies the model with material found in a separate collection, can put the latest repair manual in front of the model at prediction time. Neither step by itself trains the model, although a system can combine either one with fine-tuning.

Fine-tuning can change what the model tends to say, but it is not a reliable way to look up an exact or changing fact. The manual can be replaced directly in a retrieval system; knowledge encoded in model weights is harder to inspect or replace one fact at a time.

## Where it can go wrong

An adapted model can fit its training examples too closely and do worse on new ones, a problem called [overfitting](entry:overfitting). It can also become better at the new task while getting worse at tasks the base model handled well. A useful check therefore keeps the intended task and the earlier behavior separate: a gain on one is not evidence of a gain on the other.
