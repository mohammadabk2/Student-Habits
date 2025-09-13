# HW1

## The Role of the Bias Term

The bias term, represented by a column of ones, allows the model to shift the decision boundary of the sigmoid function up or down, independent of the input features. Without a bias term, the decision boundary would be forced to pass through the origin (0,0) of the feature space, which would severely limit the model's ability to fit data that isn't centered there.

giving the model the flexibility to make accurate predictions even when the relationships between features don't start at zero

## The Sigmoid Function

Mapping to Probabilities squash any input value into a range that can be interpreted as a probability.

    in binary classification problem the output of the sigmoid function can be directly interpreted as the probability of the input belonging to the positive class.

- when the input z is a very large negative number the function approaches 0

- when its a very large postive number the functions approaches  1

- when the input is zero the output is 0.5

## Log Loss

used in binary classification

- np.clip clips the y_pred to a range between the choosen epsilon and 1 - epsilon this safeguars against taking the log of 0 or 1.

- The log loss formula quantifies how well a model's predicted probabilities (y_pred) match the actual labels (y_true). It works by punishing incorrect predictions severely. If the true label is 1 and the prediction is close to 0, the loss becomes very high. Conversely, if the true label is 0 and the prediction is close to 1, the loss is also high. The use of logarithms ensures that the penalty grows exponentially as predictions deviate from the truth. The negation is applied because logarithms of numbers between 0 and 1 are negative, and we want to represent loss as a positive value.

- np.mean returns the mean log loss foe the entire dataset a lower mean log loss indicates a better performig model.

## compute_categorical_log_loss

used in multiclass classification, it uses One-Hot Encoding For each data point, the true label is converted into a one-hot encoded vector. This is a vector of zeros with a single 1 at the index corresponding to the correct class. this vector is multipled with the log probaibilty for each class and the result is negated

## compute f1_means

takes the pred and true values anc calculates the f1 score for each class independently and then take the unweighted average of those scores this means that each class regardless of how many instance it has contributes equally to the final score

## gradient function

This function calculates how much each of the model's weights contributes to the overall error.

## The gradient_descent Function

It repeatedly adjusts the model's weights to find the best possible fit for the data.

in a lopp it updates the weight by subtracting alpha (learning rate) times the gradient function

    a small alpha means low precise steps while a large alpha means bigger potentially overshooting steps

then it calculoates the new log loss if the improvment is very small the loop breaks

## one vs all

train multiple individual logistic regression models, one for each class, and then use these models to make predictions and evaluate the performance on a validation set.

the idea is to transform a multi class problem into a set of independent binary classification problems.

trains a model for each class where each model is an expert at distinguishing its class from all others

## pipeline to improve model performence on confused classes

the confused classes are extracted and used to train a dedicated binary classifier and the original labels are mapped to new binary labels

the main multi class model is run on the validation data as usual generating predictions the smaples identified as confused by the main model are passed to this new binary model for a second predicition and the new models predictions are converted back to the original class labels

the main models predictions for the confused classes are corrected by relacing them with the more refined predictions form the specialized binary model

## Softmax

trains a single model that outputs a vector of socres one for each class these raw scores are then processed by the softmax function, which normalizes them into a set of probabilities that add up to 1.
