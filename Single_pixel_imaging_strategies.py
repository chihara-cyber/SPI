# References
# - Website: https://github.com/Ignoramus-Sage/SIngle-Pixel-Imaging-Compressed-Sensing/blob/main/CS_SPI.ipynb

import numpy as np
from matplotlib import pyplot as plt
import imageio
from math import *
from skimage import color
from skimage.transform import resize
from scipy.optimize import line_search
from scipy.linalg import hadamard
import itertools
from skimage import data, color, transform
from PIL import Image

def sign_change(row):
    """Implements the sign change count in a given matrix row
    
    Inputs : 
        row : A 1D array-like 
    Outputs : 
        The count of sign change
    """
    return len(list(itertools.groupby(row, lambda row: row>0))) - (row[0]>0)

def walsh_mat(n,smpl_ratio,flag_cs=True):
    """Implements walsh matrix 
    Inputs :
        n : The squared root size of the walsh matrix
        flag_cs : compressive sensing
    Outputs : 
        Walsh matrix of size n**2
    """
    if flag_cs:
        hadamard_mat = hadamard(n**2)
        idx = [sign_change(hadamard_mat[j,:]) for j in range(hadamard_mat.shape[0])]
        walsh_mat = hadamard_mat[idx,:]
        modulation_mat = np.zeros((n, n, round(n*n*smpl_ratio)))
        for i, row in enumerate(walsh_mat[:round(n*n*smpl_ratio),:]):
            #plt.figure()
            #plt.imshow(row.reshape(n,n),cmap="gray")
            #plt.show()
            modulation_mat[:, :, i] = row.reshape(n, n)
        return np.array(modulation_mat)
    else:
        hadamard_mat = hadamard(n**2)
        idx = [sign_change(hadamard_mat[j,:]) for j in range(hadamard_mat.shape[0])]
        return hadamard_mat[idx,:]

def basis_scan(img, basis="Hadamard"):
    """ Simulates a basis scan algorithm 
    
    Inputs : 
        img : The image to bereconstructed
        
    Outputs :
        A flattened version of the reconstructed image
    """
    if basis=="Hadamard":
        print("Computing Hadamard Matrix")
        pttrn_mat = hadamard(img.shape[0]**2)
    elif basis=="Walsh":
        print("Computing Walsh Matrix")
        pttrn_mat = walsh_mat(img.shape[0])
    else:
        print("Basis can be either Hadamard or Walsh, termination reconstruction")
        return None
    print("Reconstructing...")
    X = pttrn_mat@img.reshape(-1,1)

def correlation_modulation_method(A, b):
    """ Implements correlation moduation single pixel reconstruction
    
    Inputs : 
        A: Measurements matrix
        b: Measuremets vector
        
    outputs :
        A flattened version of the image
    """
    return np.mean(np.multiply(A,b), axis=0) - np.mean(b) * np.mean(A, axis=0)

def DGI(pttrn_mat, b):
    """ Implements Differential ghost imaging single pixel reconstruction
    
    Inputs : 
        pttrn_mat: Patterns matrix
        b: Measurement vector
        
    outputs : 
        The reconstructed image
    """
    as_mean, ab_meam = 0, 0
    for i in range(pttrn_mat.shape[2]):
        pttrn = pttrn_mat[:,:,i]
        ab_meam = (ab_meam*i + pttrn*b[i])/(i+1)
        as_mean = (as_mean*i + np.sum(pttrn)*pttrn)/(i+1)
    return ab_meam - np.mean(b) - np.mean(b)/np.mean(np.sum(pttrn_mat, axis=2)) * as_mean

def GD(A, b, max_iter=10000, tol=1e-6, verbose=True):
    """ Implements gradient descent algorithm
    
    Inputs : 
        A : Measurements matrix
        b : Measurements vector
        max_iter : The maximum number of iterations
        tol : The tolerance of needed for the convergence to be reached
        verbose : A flag for printing the threshold and the iterations count
        
    Outputs : 
        A flattened version of the reconstructed image (a vector)
    """
    x =  np.zeros((A.shape[1], 1)) # initial guess
    r, eps, i = b - A@x, 1, 0 #residual and the threshold (set to 1 just for initialisation)
    while(i<=max_iter and eps>tol):
        grad = -2*A.T@r # gradient computation 
        step = -grad.T@A.T@r/(grad.T@A.T@A@grad) # Optimal step
        x -= step*grad # gradient descent step 
        eps, r = r, b - A@x # updating the residual
        eps = np.abs(np.linalg.norm(eps) - np.linalg.norm(r)) # Computing the threshold
        if  verbose and i%10==0:
            print("Iteration number {} out of {}, the error is {}".format(i, max_iter, eps))
        i += 1
    return (x-np.min(x))/(np.max(x)-np.min(x))

def CGD(A, b, max_iter=10000, tol=1e-6, verbose=True):
    """ Implements conjugate gradient descent algorithm

    Inputs : 
        A : Measurements matrix
        b : Measurements vector
        max_iter : The maximum number of iterations
        tol : the tolerance of needed for the convergence to be reached
        verbose : A flag for printing the threshold and the iterations count
        
    Outputs : 
        A flattened version of the reconstructed image (a vector)
    """
    x, A, b = np.ones((A.shape[1],1)), A.T@A, A.T@b # initial guess and input transformation
    r, i = b - A@x, 0
    r_prev, grad, eps = r, r, np.linalg.norm(r)
    while(i<=max_iter and eps>tol):
        i += 1
        step = r.T@r / (grad.T@A@grad) # Optimal step computation
        x += step*grad # gradient descent step (inversed sign in the step explaings the +)
        r = b - A@x # residual computation
        grad = r + (r.T@r/(r_prev.T@r_prev))*grad # gradient computation
        eps = np.abs(np.linalg.norm(r)-np.linalg.norm(r_prev))
        r_prev = r
        if verbose and i%10==0:
            print("iteration number {} out of {}, the error is {}".format(i, max_iter, eps))
    return (x-np.min(x))/(np.max(x)-np.min(x))

def ZeroPadding_IHT():
    """
    ここは0埋めしてからHadamard Transformするコードにする。
    """
    pass

def _obj_func(x, A, b):
    """Implement the opposite of the log likelihood of Poisson distriburtion

    Inputs:
        x : The points where the object function is tobe computed
        A : The measurement matrix
        b : The measurement vector
    """
    eps = np.finfo(np.float32).eps # used for the Log to avoid Log(0)
    return np.sum(A@x-b*np.log(np.abs(A@x+eps))) # absolute value is added for to avoid errors in the log

def _back_track(x, A, b, _obj_func, grad, alpha=0.1, beta=0.5):
    """Implement the back track line search algorithm for optimal step size search

    Inputs :
        x : The points of where the objective function is to be computed
        A : The measurement matrix
        b : The measurement vector
        obj_func : The objective function needed for the algorithm
        grad : the computed grad at point x
        alpha, beta : parameters for the back track algorithm set by the user tune them to control the speed

    Outputs : 
        The optimal step size
    """
    assert (0<=alpha<=1) and (0<=beta<=1) # Assert that both values are between 0 and 1
    temp = x / grad # keep the step not so large, so that x>0, trick take from the author of 1
    temp = np.where(temp<0, 1, temp)
    step = min(1, np.min(temp)) # inital step size
    while _obj_func(x-step*grad, A, b)> (_obj_func(x, A, b)-alpha*step*grad.T@grad):
        step *= beta # descrease the step
    return step

def Poisson_mle(A, b, max_iter=10000, tol=1e-6, verbose=True):
    """Imprelents the Poisson maximum likelihood single pixcel reconstruction

    Inputs :
        A : measurement matrix
        b : measurement vector
        max_iter : The maximum number of iterations
        tol : the tolerance of needed for the convergence to be reached
        verbose : A flag for printing the threshold and the iterations count

    Outputs : 
        A flattened version of the reconstructed image (a vector)
    """
    x = np.ones((A.shape[1], 1)) # initial guess
    r, i, eps = b - A@x, 0, 1
    while(i<=max_iter and eps>tol):
        grad = A.T@(1-b/A@x) # gradient computation
        # search for optimal step size
        step = _back_track(x, A, b, _obj_func, grad)
        x -= step*grad # gradient descent step
        eps, r = r, b - A@x
        eps = np.abs(np.linalg.norm(r)-np.linalg.norm(eps))
        if verbose and i%10==0:
            print("Iteration number {} out of {}", "the error is {}".format(i, max_iter, eps))
        i += 1
    return x

def alternate_projection(pttrn_mat, measurements, max_iter=10000, tol=1e-6, verbose=True):
    """Implements the alternate projection algorithm for single pixel reconstruction

    Input :
        pttrn_mat : Patterns matirix
        b : Measurement vector
        max_iter : The maximum number of iterations
        tol : The tolerance of needetd for the convergence to be reached
        verbose : A flag for printing the threshold and iterations count

    Output : 
        The reconstructed image
    """
    rows, cols, lyrs = pttrn_mat.shape # to compute the measurement matrix, for error evaluation
    img_rcnst, i, eps = np.ones((rows, cols)), 0, 1 # initialisation
    A = pttrn_mat.reshape(rows*cols, lyrs).T
    r = measurements - A@img_rcnst.flatten()
    while(i<=max_iter and eps>tol):
        for j in range(lyrs):
            aux = img_rcnst*pttrn_mat[:, :, j] # ここはパターンマスクと再構成像の内積(積の全強度)
            temp = aux # tempもパターンマスクと再構成像の内積(積の全強度)
            aux = aux - np.mean(aux) + measurements[j] / np.size(aux)
            img_rcnst = np.abs(img_rcnst + pttrn_mat[:, :, j] / np.max(pttrn_mat[:, :, j])**2 * (aux - temp))
        eps, r, = r, measurements - A@img_rcnst.flatten()
        eps = np.abs(np.linalg.norm(r) - np.linalg.norm(eps))
        if verbose and i%10==0:
            print("Iteration number {} out of {}, the error is {}".format(i, max_iter, eps))
        i += 1
    return (img_rcnst-np.min(img_rcnst))/(np.max(img_rcnst)-np.min(img_rcnst))

# 離散コサイン変換の基底行列を生成する
def dct_basis(rows, cols):
    """Implments DCT basis generation

    Inputs :
        rows : The number of rows
        cols : The number of columns

    Outputs :
        The DCT basis matrix of size rows*cols squared
    """
    assert rows>0 and cols>0 # 配列が与えられなければ停止する
    sz = rows*cols # The size of a single dimension of the matrix
    x = np.tile(np.arange(rows), cols)
    y = np.zeros((sz, 1))
    for idx in range(cols):
        y[idx*rows+1:idx*rows+rows] = idx
    DCT_mat, idx = np.zeros((sz, sz)), 0 #initialisation
    for i in range(rows):
        for j in range(cols):
            ai, aj = sqrt(2/rows), sqrt(2/cols)
            if i == 0:
                ai = 1/sqrt(rows)
            if j == 0:
                aj = 1/sqrt(rows)
            DCT_mat[idx] = ai*aj*np.multiply(np.cos(pi*(2*x+1)*i/(2*rows)), np.cos(pi*(2*y+1)*j/(2*cols)).ravel()) # multiplyでHadamard積を取った後にravelで平坦化
            idx += 1
    return DCT_mat

# 画像が滑らかであることを仮定するような変換をする
def grad_op(rows, cols):
    """ Implements the gradient operator matrix up to order 2

    Inputs :
      rows : The number of rows
      cols : The number of cols

    Outputs : 
      the gradient operator matrix of 
    """
    # この辺はラプラシアンフィルタや微分フィルタで説明がつく
    grad_1, grad_2 = [1, -1], [1, -2, 1] # first and second derivatives in the x and y directions
    
    grad_xy =[-1, 1, 1, -1] # cross derivative (df^2/dxy)
    
    #storing matrices H1 to H5 for all the derivatives 
    # gradient operator matrix in x direction
    temp = np.zeros((rows*(cols-1), rows*cols))
    for i in range(rows):
        for j in range(cols-1):
            temp[i+j*rows, i+j*rows],  temp[i+j*rows, i+(j+1)*rows] = grad_1[0], grad_1[1]       
    G = temp
    
    # Gradient operator matrix for the y direction 
    temp = np.zeros(((cols*(rows-1), rows*cols)))
    for i in range(rows-1):
        for j in range(cols):
            temp[i+j*(rows-1), i+j*rows],  temp[i+j*(rows-1), i+1+j*rows] = grad_1[0], grad_1[1]
    G = np.vstack((G, temp))
    
    # Grdient operator matrix for x^2 derivation 
    temp = np.zeros((rows*(cols-2),rows*cols))
    for i in range(rows):
        for j in range(cols-2):
            temp[i+j*rows, i+j*rows] = grad_2[0]
            temp[i+j*rows, i+(j+1)*rows] = grad_2[1]
            temp[i+j*rows,i+(j+2)*rows] = grad_2[2]
    G = np.vstack((G, temp))
    
    # Grdient operator matrix for y^2 derivation 
    temp = np.zeros(((rows-2)*cols, rows*cols))
    for i in range(rows-2):
        for j in range(cols):
            temp[i+j*(rows-2), i+j*rows] = grad_2[0]
            temp[i+j*(rows-2), i+1+j*rows] = grad_2[1]
            temp[i+j*(rows-2),i+2+j*rows] = grad_2[2] 
    G = np.vstack((G, temp))

    # Grdient operator matrix for xy derivation  
    temp = np.zeros(((rows-1)*(cols-1), rows*cols))
    for i in range(rows-1):
        for j in range(cols-1):
            temp[i+j*(rows-1), i+j*rows] = grad_xy[0]
            temp[i+j*(rows-1), i+1+j*rows] = grad_xy[1]
            temp[i+j*(rows-1),i+(j+1)*rows] = grad_xy[2] 
            temp[i+j*(rows-1),i+1+(j+1)*rows] = grad_xy[2] 
    G = np.vstack((G, temp))
    
    return G

# Non linear iterative methods
# 拡張ラグランジュ法でLASSOを解く
def NLM(A, b, rows, cols, method='DCT', rho=0.7, mu_max=(5, 5), max_iter=10000, tol=1e-6, verbose=True):
    if method == 'DCT':
        print("Computing DCT basis matrix")
        S = dct_basis(rows, cols) #離散コサイン変換
    elif method == 'grad_img':
        print("Computing 2nd order Gradient operator")
        S = grad_op(rows, cols)
    else:
        print("Prior can be one of grad_img or DCT, terminating reconstruction...")
        return None
    x, i, eps = np.ones((A.shape[1], 1)), 0, 1
    mu, y1, y2 = np.ones((2,1)), np.ones((S.shape[0], 1)), np.ones_like(b)
    r = b - A@x
    while(i<=max_iter and eps>tol):
        print(i)
        # S:離散コサイン変換 基底行列
        c = S@x + y1/mu[0]
        c = np.where(c-1/mu[0],
                    c>1/mu[0],
                    np.where(c+1/mu[0], c<-1/mu[0], 0))
        x = np.linalg.solve(mu[0]*S.T@S + mu[1]*A.T@A, 
                            mu[0]*S.T@(c-y1/mu[0]) + mu[1]*A.T@(b-y2/mu[1]))
        y1 += mu[0]*(S@x - c)
        y2 += mu[1]*(A@x - b)
        mu[0], mu[1] = min(rho*mu[0], mu_max[0]), min(rho*mu[1], mu_max[1])
        eps, r = r,  b - A@x
        eps = np.abs(np.linalg.norm(eps) - np.linalg.norm(r))
        if  verbose and i%10==0:
            print("Iteration number {} out of {}, the error is {}".format(i, max_iter, eps))  
        i += 1
    return (x-np.min(x))/(np.max(x)-np.min(x))

def RMSE(img_og, img_reconst):
    """ Implements the root mean squared error
    Inputs :
      img_or : original image
      img_reconst : reconstructed image
    
    Outputs : 
      The RMSE value
    """
    err = np.linalg.norm(img_og-img_reconst)/np.sqrt(img_reconst.size)
    return err/np.mean(img_og)

def main():
    # Global parameters needed for reconstruction algs
    pxl_cnt = 64 # pixel cout in each dimension of image
    smpl_ratio= 0.2 # sampling ratio ここを変えることで
    # Reading an input image
    #file_name = "./Tokyotower.jpg" # select the image name
    #img_in = imageio.v2.imread(file_name) # Read the image
    img = data.chelsea()
    img = Image.fromarray((color.rgb2gray(img)*255).astype(np.uint8))
    #img_gray = color.rgb2gray(img_in)
    img = img.resize((pxl_cnt, pxl_cnt), Image.BICUBIC).convert("L")
    img = np.array(img)
    plt.imshow(img, cmap="gray")
    plt.show()

    # Computing the measurements
    pttrn_cnt = round(smpl_ratio*pxl_cnt**2) # The number of illumination patterns
    #pttrn_mat = np.random.uniform(low=0.0, high=1.0,size=(pxl_cnt, pxl_cnt, pttrn_cnt)) # Computing the patterns, uniform distribution
    #print(type(pttrn_mat))
    pttrn_mat = walsh_mat(pxl_cnt,smpl_ratio)
    print(pttrn_mat.shape)
    #pttrn_mat = walsh_mat(img.shape[0])
    measurements = np.sum(np.sum(np.multiply(np.tile(img[:, :, np.newaxis], [1, 1, pttrn_cnt]), pttrn_mat), axis=0), axis=0)
    measurements = measurements.reshape(-1, 1)

    # Initialisation
    rows, cols, lyrs = pttrn_mat.shape
    A = pttrn_mat.reshape(rows*cols, lyrs).T # 要素ごとに積を取って和を取る。転置して行列演算で簡単に求まる。

    # SPI conjugate gradient descent (CGD) reconstruction
    # print('Reconstructing using the CGD method. \n')
    # res = CGD(A, measurements, max_iter=10000, tol=1e-3).reshape(pxl_cnt, pxl_cnt)
    # print('Reconstructed image : ') 
    # plt.imshow(res,cmap='gray')


    # Reconstruction by SPI gradient descent.
    #print("Reconstructing using the GD method. \n")
    #res = GD(A, measurements, max_iter=1000, tol=1e-2).reshape(pxl_cnt, pxl_cnt)

    # res = alternate_projection(pttrn_mat, measurements, max_iter=100, tol=1e-2)

    # print('Reconstructed image : ') 
    # plt.imshow(res,cmap='gray')
    # plt.axis('on')
    # plt.title('Recovered image')
    # plt.colorbar()
    # plt.show()

    # SPI Total variation prior reconstruction
    print('Reconstructing using the Sparse representation prior method. \n')
    res = NLM(A, measurements, rows, cols, method='grad_img',  max_iter=100, tol=1e-2).reshape(pxl_cnt, pxl_cnt)
    print('Reconstructed image : ') 
    plt.imshow(res,cmap='gray')
    plt.axis('on')
    plt.title('Recovered image')
    plt.colorbar()
    plt.show()

    # SPI Sparse representation prior reconstruction
    print('Reconstructing using the Sparse representation prior method. \n')
    res = NLM(A, measurements, rows, cols, method='DCT', tol=1e-2).reshape(pxl_cnt, pxl_cnt)
    print('Reconstructed image : ') 
    plt.imshow(res,cmap='gray')
    plt.axis('on')
    plt.title('Recovered image')
    plt.colorbar()
    plt.show()

    """
    # Reconstruction
    print("Reconstruction...")

    # Computing the measurements
    pttrn_cnt = round(smpl_ratio*pxl_cnt**2) # The number of illumination patterns
    pttrn_mat = np.random.uniform(low=0.0, high=1.0,
                                  size=(pxl_cnt, pxl_cnt, pttrn_cnt)) # Computing the patterns, uniform distribution
    measurements = np.sum(np.sum(np.multiply(np.tile(img[:, :, np.newaxis], [1, 1, pttrn_cnt]), pttrn_mat), axis=0), axis=0)
    measurements = measurements.reshape(-1, 1)
    plt.imshow(DGI(pttrn_mat, measurements).reshape(pxl_cnt, pxl_cnt), cmap='gray')
    plt.show()

    # Initialisation
    rows, cols, lyrs = pttrn_mat.shape
    A = pttrn_mat.reshape(rows*cols, lyrs).T

    # SPI correlation modulation reconstruction 
    print('Reconstructing using the correlation modulation method. \n')
    res = correlation_modulation_method(A, measurements).reshape(pxl_cnt, pxl_cnt)
    print('Reconstructed image : ') 
    plt.imshow(res,cmap='gray')
    plt.show()
"""

if __name__ == "__main__":
    main()