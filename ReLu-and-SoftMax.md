ReLu and SoftMax 
If you are new in exploring neural network concepts, ever wondered why use ReLu in input layer and SoftMax in output layer? but not the other way around? 
Here is why: 
ReLu 
ReLu is non-linear and differentiable algorithm. It does not allow all the neurons in the hidden layers to be active. For any negative value of x, the derivative is 0 and for any positive value the value is passed as it is. 
 
Source: machinelearningmastery.com
o	Equation: f(x) = max(0,x) where x is Wx + b (w = weigths, b = bias) 
o	Range: (0, + )
o	Experiment:
	What happens when you have x = -10? you get 0
	What happened when you have x = 0? You get 0 
	What happens when you have x = 10? You gey 10
o	Function:
def ReLu(x):
if x>0:
     return x
else:
      return 0 

It needs to turn the values to 0 for x less than or equal to 0, creating sparse representations. This has important implications in back-propagation while training the data, making it computationally efficient. Does not work on any probability function like in SoftMax. 
SoftMax
SoftMax function is a multinomial logistic classifier, i.e it can handle multiple classes. Since it helps in classifying the data into multiple classes, it is typically used in last layer (output layer) of the neural network. The output would be probabilities of each datapoint belonging to a particular class. 

 
Source: Towardsdatascience.com 
o	Function:
def softmax(x):
exp_x = np.exp(x – np.max(x, axis=1, keepdims=True)
return exp_x / np.sum(exp_x, axis=1, keepdims=True) 

Sigmoid functions and their combinations are generally works better in the case of classification problems. Non-zero in nature creating dense representations.  