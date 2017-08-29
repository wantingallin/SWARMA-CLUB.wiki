
pytorch的几个基本操作:

backward   .grad  expand_as  .data  mm  add_

####Tensor

Pytorch的运算单元也叫做`Tensor`（张量）。我们可以将张量理解为一个多维数组，一阶张量即为一维数组，通常叫做向量（vector）；二阶张量即为二维数组，通常叫做矩阵（matrix）；三阶张量即为三维数组；n阶张量即为n维数组，有n个下标。

Numpy中的array也是一个n维数组，那么array和pytorch中的tensor有什么区别呢?
最大的不同在于torch中的`tensor`是可以在GPU中计算的，这大大提高了运算速度。在pytorch中提供了`numpy`和`torch.tensor`之间的简单转化语句：
从numpy到tensor的转化：`torch.from_numpy(a)`；
从tensor到numpy的转化：`a.numpy()`。
首先生成`torch.`tensor与numpy 的`array`

```
x_tensor=torch.randn(2,3)
y_numpy=np.random.randn(2,3)
```

将tensor转化为numpy：

```
x_numpy=x_tensor.numpy()
```

将numpy转化为tensor：

```
y_tensor=torch.from_numpy(x_torch)
```

那pytorch是如何在GPU上使用tensor呢？通常的做法是需要判断你的计算机是否能够使用GPU，判断语句为：`if torch.cuda.is_available()`， 如果输出是yes，则表明可以将tensor放到GPU上面进行运算，则只需要将你定义的tenor转化到GPU上即可，例如，将`x,y`放到GPU上，则你只需要

```
x=x.cuda() 
y=y.cuda()
print(x+y)
```

当然也有可能你的计算机版本设置不支持GPU，这种情况下可以考虑在云服务器平台上面运行，如FloydHub平台，https://www.floydhub.com/。
张量的基本运算语法有很多，包括换位、索引、切片、数学运算、线性算法和随机数等等。详见：[torch - PyTorch 0.1.9 documentation](http://pytorch.org/docs/master/torch.html)。

具体介绍Pytorch中几个基本的张量运算。
首先导入pytorch的包

```
import torch 
```

创建一个5*3的二阶张量，随机矩阵：

```
x=torch.rand(5,3) 
```

创建一个5*3的全是1的张量，全是1的矩阵：

```
x=torch.ones(5,3) 
```

创建一个5*3的全是0的张量，全是0的矩阵：

```
x=torch.zeros(5,3) 
```

张量的加法运算：（前提是张量的尺寸一样，矩阵一样，符合矩阵加法运算）

```
x=torch.zeros(5,3) 
y=torch.ones(5,3)
 z=x+y 
```

张量的乘法`（mm：matrix multiple）`要符合矩阵运算的法则：

```
q=x.mm(y.t)#y.t表示矩阵y的转置 
```

####动态计算图

pytorch相比与tensorflow来说，最大的特点是可以构建动态计算图，计算图由节点（`variable`）和边（`function`）组成，`variable`代表参与运算的数据，有输入数据和输出数据；连边代表运算或者函数映射，通过连边function实现了从输入variable到输出variable的转换。构建动态计算图，在pytorch中可以利用“`.backward()`”自动地进行反向传播算法，进行参数的更新。


####Varibale

为了解释动态计算图，需要先了解一个重要的命令，叫做自动微分变量（atuograd.Variable）这是一种新的数据结构，Variable 和tensor有什么区别呢？tensor只是一种张量的数据形式，可以进行多种运算，但是无法构建计算图。而在Variable中可以构建计算图。Variable包含了三个重要的参数，不仅保存了tensor形式的数据data（即计算图中的节点），还保存产生这个`Variable`的`Function`（即计算图中的边），通过`.creator`查看是哪个函数输出了这个Variable，还有"`.grad`"用于存储叶节点variable的梯度值。在forward的阶段，通过“`variable`”和“`function`”构建了计算图，在backward阶段，通过"`.backward` "计算反向传播的导数，并将叶节点的导数值存储在"`.grad`"中，非叶节点是不能返回导数的，如果我们使用print打印出非叶节点的导数值，均为0。（在新版本的pytorch中`.creator`已改为`grad.fn`）

####torch.autograd.backward
用于自动求反向梯度的算法， 给定叶节点的Variable，累加计算计算图中变量的梯度和， 计算图可以通过链式法则求导。所以在调用此函数之前需要将叶节点的梯度清零。


举出一个小例子，比如我们需要通过pytorch构建$y=x+2$的计算图，分析可想$$x,y$$均为`variable`，对应的函数为$y=x+2$
对应的pytorch语句为
首先导入pytorch中自动微分变量

```
from torch.autograd import Variable
```

 创建一个叶节点Variable，包裹了一个2*2张量$x$，将需要计算梯度属性置为True
`x = Variable(torch.ones(2, 2), requires_grad=True) 
x`
输出$x$,$x$是一个variable

```
Variable containing:
 1  1
 1  1
[torch.FloatTensor of size 2x2]
```
进行函数运算,得到variable $y$

```
y = x + 2 
```
通过`y.creator `查看variable的creator属性

```
<torch.autograd._functions.basic_ops.AddConstant at 0x11714fba8>
```
由上述表示可知`.creator `储存的是函数的信息，`AddConstant`表示函数进行的运算时加上了常数

再进行函数运算$z=y*y$,得到variable $z$

```
z = y * y  #可以进行各种符合运算
z.creator
```
通过`z.creator `查看variable  $z$的creator属性

```
<torch.autograd._functions.basic_ops.Mul at 0x1167f7048>
```
由上述表示可知`.creator `储存的是函数的信息，`.Mul`表示函数进行的运算是乘法
