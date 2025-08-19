import numpy as np
from scipy.sparse.linalg import eigsh
import time
from prettytable import PrettyTable

M = 6

A = np.load('matrix.npy')

def timed_execution(func, *args, **kwargs): #function that calculate the execution time of a specific function
    start = time.time()
    func(*args, **kwargs)
    end = time.time()
    print(f"time taken : {end - start}")


def All(A): #function that calculated every eigenvalue with eig
    eigenvalues, eigenvectors = np.linalg.eig(A)
    sorted_indices = np.argsort(np.abs(eigenvalues))
    eigenvalues_sorted = eigenvalues[sorted_indices]
    eigenvectors_sorted = eigenvectors[:, sorted_indices]
    return eigenvalues_sorted, eigenvectors_sorted

def Lanczos(A, M):
    eigenvalues, eigenvectors = eigsh(A, k=M, which='SM')  # 'SM' find the k smallest eigenvalues
    return eigenvalues, eigenvectors


def inverse_power_method(matrix, init_vec: np.ndarray, max_iterations, tolerance):
    """
    Executes the Inverse Power Method to approximate an eigenvalue and eigenvector of a matrix.

    This algorithm identifies the smallest eigenvalue and the corresponding eigenvector.

    Parameters:
    matrix (np.ndarray): The target matrix for eigenvalue computation.
    init_vec (np.ndarray): Initial estimate for the eigenvector.
    max_iterations (int, optional): Maximum allowable iterations. Defaults to 10,000.
    tolerance (float, optional): Convergence tolerance. Defaults to 1e-10.

    Returns:
    tuple: A tuple containing:
        - float: The estimated eigenvalue.
        - np.ndarray: The corresponding eigenvector.
    """

    init_vec = init_vec / np.linalg.norm(init_vec)
    eig_pred = 1e8
    eig_cur = 0
    k = 0

    while k < max_iterations and np.abs(eig_pred - eig_cur) >= tolerance:
        eig_pred = eig_cur
        v_cur = np.linalg.solve(matrix, init_vec)
        eig_cur = np.dot(init_vec, v_cur)
        init_vec = v_cur / np.linalg.norm(v_cur)
        k += 1
    return 1 / eig_cur, init_vec


def inverse_power_method_shift(matrix: np.ndarray, init_vec: np.ndarray, shift: float, max_iterations: int = 1000, tolerance: float = 1e-10):
    """
    Executes the Inverse Power Method to approximate an eigenvalue and eigenvector of a matrix.

    This algorithm identifies the eigenvalue nearest to a given shift value and the corresponding eigenvector.

    Parameters:
    matrix (np.ndarray): The target matrix for eigenvalue computation.
    init_vec (np.ndarray): Initial estimate for the eigenvector.
    shift (float): The shift parameter used in the method, serving as an initial eigenvalue guess.
    max_iterations (int, optional): Maximum allowable iterations. Defaults to 10,000.
    tolerance (float, optional): Convergence tolerance. Defaults to 1e-10.

    Returns:
    tuple: A tuple containing:
        - float: The estimated eigenvalue.
        - np.ndarray: The corresponding eigenvector.
    """
    init_vec = init_vec / np.linalg.norm(init_vec, 2)
    shift_matrix = shift * np.eye(matrix.shape[0])
    prev_eigenvalue, curr_eigenvalue, iteration = 0, shift, 0

    while iteration < max_iterations and np.abs(curr_eigenvalue - prev_eigenvalue) >= tolerance * np.abs(curr_eigenvalue):
        next_vec = np.linalg.solve(matrix - shift_matrix, init_vec)
        prev_eigenvalue = curr_eigenvalue
        curr_eigenvalue = np.dot(next_vec, init_vec)
        init_vec = next_vec / np.linalg.norm(next_vec, 2)
        iteration += 1

    return shift + 1 / curr_eigenvalue, init_vec

def compute_eigenpairs_with_shift(matrix: np.ndarray, num_eigenpairs: int, initial_guess : np.ndarray, mode : str, shift : float = 0.0, max_iterations: int = 1000, tolerance: float = 1e-10):
    """
    Applies the Inverse Power Method with shifts to compute multiple eigenvalues and eigenvectors if mode = Gershgorin.
    Applies the Inverse Power Method without shifts to compute multiple eigenvalues and eigenvectors if mode = Random.

    Parameters:
    matrix (np.ndarray): The input matrix for eigenvalue and eigenvector computation.
    num_eigenpairs (int): The number of eigenvalues and eigenvectors to compute.
    max_iterations (int, optional): Maximum iterations for the method. Defaults to 10,000.
    tolerance (float, optional): Convergence tolerance. Defaults to 1e-10.

    Returns:
    tuple: A tuple containing:
        - list[float]: List of computed eigenvalues.
        - np.ndarray: Matrix of corresponding eigenvectors (columns).
    """
    working_matrix = matrix.copy()
    eigenvalues = np.zeros(num_eigenpairs)
    eigenvectors = np.zeros((matrix.shape[0], num_eigenpairs))

    for count in range(num_eigenpairs):
        if mode == 'Gershgorin':
            if count == 0:
                eigenvalues[count], eigenvectors[:, count] = inverse_power_method_shift(working_matrix, initial_guess, shift=shift, max_iterations=max_iterations, tolerance=tolerance)
            else:
                eigenvalues[count], eigenvectors[:, count] = inverse_power_method_shift(working_matrix, initial_guess, shift=eigenvalues[count-1], max_iterations=max_iterations, tolerance=tolerance) #using the last eigenvalue founded instead that the initial_eig_guess improve speed of about 30%

        elif mode == 'Random':
            eigenvalues[count], eigenvectors[:, count] = inverse_power_method(working_matrix, initial_guess, max_iterations=max_iterations, tolerance=tolerance)
        else:
            raise AttributeError('Modes can be Random or Gershgorin')

        current_vec = eigenvectors[:, count].reshape(-1, 1)
        working_matrix += 1e15 * eigenvalues[count] * (current_vec @ current_vec.T)
    return eigenvalues, eigenvectors


def compute_eigenpairs_with_deflation(matrix: np.ndarray, num_eigenpairs: int, initial_guess : np.ndarray, shift : float, max_iterations: int = 1000, tolerance: float = 1e-10):
    """
        Applies the Inverse Power Method with shifts to compute multiple eigenvalues and eigenvectors with the deflation method

        Parameters:
        matrix (np.ndarray): The input matrix for eigenvalue and eigenvector computation.
        num_eigenpairs (int): The number of eigenvalues and eigenvectors to compute.
        max_iterations (int, optional): Maximum iterations for the method. Defaults to 10,000.
        tolerance (float, optional): Convergence tolerance. Defaults to 1e-10.

        Returns:
        tuple: A tuple containing:
            - list[float]: List of computed eigenvalues.
            - np.ndarray: Matrix of corresponding eigenvectors (columns).
        """
    working_matrix = matrix.copy()
    eigenvalues = np.zeros(num_eigenpairs)
    eigenvectors = np.zeros((matrix.shape[0], num_eigenpairs))
    n = matrix.shape[0]
    B = np.zeros((n, n))
    alpha_list = np.array([])
    
    for i in range(num_eigenpairs):
        if i == 0:
            eigenvalues[i], xi = inverse_power_method_shift(working_matrix, initial_guess, shift=shift, max_iterations=max_iterations, tolerance=tolerance)  # xi it's not yet of the correct dimension to be added to eigenvectors of original matrix
            eigenvectors[:, i] = xi
        else:
            initial_guess = np.delete(initial_guess, i)
            eigenvalues[i], xi = inverse_power_method_shift(working_matrix, initial_guess, shift=eigenvalues[i-1], max_iterations=max_iterations, tolerance=tolerance)  # using the last eigenvalue founded instead that the initial_eig_guess improve speed of about 30%
            #process to adjust the dimension of each eigenvector
            if eigenvalues[i] != eigenvalues[i-1]: #to avoid zero division
                alpha = -(B[0, 1:].T @ xi) / (eigenvalues[i] - eigenvalues[i-1]) #B[0, 1:] = b1
                alpha_list = np.insert(alpha_list, 0, alpha)
                eigenvectors[:, i] = np.concatenate([alpha_list, xi]) #insert alpha and shift all subsequent elements

        #Build Housholder matrix
        xi_ei = xi.T + np.eye(len(xi), 1).flatten()
        xi_ei = xi_ei / np.linalg.norm(xi_ei)
        P_i = np.identity(len(xi)) - 2 * np.outer(xi_ei , xi_ei)
        B = P_i @ working_matrix @ P_i
        working_matrix = B[1:, 1:]
    return eigenvalues, eigenvectors

def gershgorin(matrix : np.ndarray):
    """
    Compute an intelligent initial guess using Gershgorin circles to speed up the process

    parameters:
    - matrix : the matrix to work on

    return:
    - min_eig : it's the left element of the Gershgorin range
    """

    centers = np.diag(matrix)
    radius = np.sum(np.abs(matrix), axis=1) - np.abs(centers)
    min_eig = np.abs(centers - radius)
    return np.min(min_eig)


initial_guess = np.random.rand(A.shape[0])
initial_eig_guess = gershgorin(A)
print("All")
timed_execution(All, A)
print("\nLancazos")
timed_execution(Lanczos, A, M)
print(f"\nPower inverse method with approximation p = gershgorin initial guess and shifting: {initial_eig_guess}")
timed_execution(compute_eigenpairs_with_shift, A, M, initial_guess,'Gershgorin', initial_eig_guess)
print(f"\nPower inverse method without approximation p and shifting")
timed_execution(compute_eigenpairs_with_shift, A, M, initial_guess, 'Random')
print(f"\nPower inverse method with approximation p = gershgorin initial guess and deflation: {initial_eig_guess}")
timed_execution(compute_eigenpairs_with_deflation, A, M, initial_guess, initial_eig_guess)




eigenvalues1, eigenvectors1 = All(A) #compute all eigenpair with eig
eigenvalues2, eigenvectors2 = Lanczos(A, M) #compute only the first M with Lanczos
eigenvalues3, eigenvectors3 = compute_eigenpairs_with_shift(A, M, initial_guess, mode='Random') #compute only the first M smallest eigenpair without initial guess so using the standard inverse power method
eigenvalues4, eigenvectors4 = compute_eigenpairs_with_shift(A, M, initial_guess, mode = 'Gershgorin', shift=initial_eig_guess) #compute the first M smallest eigenpair with the shifted inverse power method so using an approximation of the smallest eigenvalue as p given by Geshgorian circle
eigenvalues5, eigenvectors5 = compute_eigenpairs_with_deflation(A, M, initial_guess, initial_eig_guess) #compute the first M smallest eigenpair using a deflation method


#Compare igenvalues with a pretty format
model_dict = {
    'eig': eigenvalues1[:M],
    'Lancazos': eigenvalues2,
    'power inverse with p (shifting)' : eigenvalues3,
    'power inverse without p (shifting)' : eigenvalues4,
    'power inverse with p (deflation)' : eigenvalues5
}

t = PrettyTable()
t.field_names = ['model'] + [f"eigenvalue {i}" for i in range(M)]
for model, value in model_dict.items():
    t.add_row([model] + list(value))

print(t)