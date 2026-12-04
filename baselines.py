import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from scipy.stats import f
from hyppo.independence import Hsic

def normal_pdf(x, mu, var):
    Z = 1 / np.sqrt(2 * np.pi * var)
    e = np.exp(-((x - mu)**2) / (2 * var))
    return Z * e

def sample_in_distribution_test(ref, x, alpha=0.05):
    """H0: x is drawn from the same distribution as ref (exchangeable with it).
    Two-sided empirical tail test. Returns (p_value, reject_H0)."""
    ref = np.asarray(ref, float).ravel()
    n = len(ref)

    # +1 counts x itself, which makes the p-value exactly valid under H0
    p_low  = (1 + np.sum(ref <= x)) / (n + 1)
    p_high = (1 + np.sum(ref >= x)) / (n + 1)
    p = min(1.0, 2 * min(p_low, p_high))
    return p, p < alpha


class CausalDiscoveryObservational:
    def __init__(self, X, Y, significance_level=0.05):
        self.X = X 
        self.Y = Y

        self.model_null = None 
        self.model_alt = None 

        self.significance_level = significance_level

        self.name = "No Name"
        self.both_directions = True

    def run():
        pass 

class NonLinearNoise(CausalDiscoveryObservational):
    def __init__(self, X, Y, significance_level=0.05):
        super().__init__(X, Y, significance_level)
        
        self.name = "Non-Linear Noise"

    def run(self):
        model_null = LinearRegression()
        model_alt = LinearRegression()

        self.model_null = model_null 
        self.model_alt = model_alt

        X = self.X 
        Y = self.Y 
    
        model_null.fit(X, Y)
        model_alt.fit(Y, X)
    
        res_x_to_y = model_null.predict(X) - Y
        res_y_to_x = model_alt.predict(Y) - X  
    
        stat, pval_null = Hsic().test(res_x_to_y, X)
        stat, pval_alt = Hsic().test(res_y_to_x, Y)

        if pval_null == 0 and pval_alt == 0:
            return False, pval_null, pval_alt
        
        return pval_null > pval_alt, pval_null, pval_alt


class CausalDiscoveryInterventional(CausalDiscoveryObservational):
    def __init__(self, X, Y, faulty_x, faulty_y, significance_level=0.05):
        super().__init__(X, Y, significance_level)

        self.faulty_x = faulty_x 
        self.faulty_y = faulty_y     

class SI_ICP(CausalDiscoveryInterventional):
    def __init__(self, X, Y, faulty_x, faulty_y, significance_level=0.05):
        super().__init__(X, Y, faulty_x, faulty_y, significance_level)   

    def _one_direction(self, x_to_y):
        X = self.X 
        Y = self.Y 
        faulty_x = self.faulty_x 
        faulty_y = self.faulty_y
        if not x_to_y:
            X = self.Y
            Y = self.X
            faulty_x = self.faulty_y
            faulty_y = self.faulty_x

        # Null: X -> Y
        model=LinearRegression() 
        model.fit(X, Y) # We fit the model in the correct direction X->Y
        residuals_normal=(Y-model.predict(X))**2
        residuals_faulty=(faulty_y-model.predict(faulty_x.reshape(1, -1)))**2

        pval = 1-(residuals_faulty > residuals_normal).mean()

        if x_to_y:
            self.model_null = model 
        else: 
            self.model_alt = model 

        return pval

    def run(self):
        pval_null = self._one_direction(x_to_y=True)
        pval_alt = self._one_direction(x_to_y=False)
    
        if pval_null == 0 and pval_alt == 0:
            return False, pval_null, pval_alt
        
        return pval_null > pval_alt, pval_null, pval_alt

    

class SI_ICP_F_Test(CausalDiscoveryInterventional):
    def __init__(self, X, Y, faulty_x, faulty_y, significance_level=0.05):
        super().__init__(X, Y, faulty_x, faulty_y, significance_level) 
        self.both_directions = False

    def _one_direction(self, X, Y, xf, yf):
        model=LinearRegression() 
        model.fit(X, Y) # We fit the model in the correct direction X->Y
        residuals_normal=(Y-model.predict(X))**2

        faulty_residual = (yf - model.predict(xf.reshape(1, -1))) ** 2

        statistic = faulty_residual / residuals_normal.mean() 
        statistic = statistic.flatten()[0]

        p_value = f.sf(statistic, 1, len(residuals_normal))

        return p_value, model

    def run(self):
        p_value, self.model_null = self._one_direction(self.X, self.Y, self.faulty_x, self.faulty_y)
        p_value_alt, self.model_alt =  self._one_direction(self.Y, self.X, self.faulty_y, self.faulty_x)

        return p_value > self.significance_level, p_value, p_value_alt

class SI_ICP_F_Test_Weighted_Residual(SI_ICP_F_Test):
    def __init__(self, X, Y, faulty_x, faulty_y, significance_level=0.05):
        super().__init__(X, Y, faulty_x, faulty_y, significance_level)

    def run(self):
        xs = np.append(self.X, [self.faulty_x] * (len(self.X) // 10)).reshape(-1, 1)
        ys = np.append(self.Y, [self.faulty_y] * (len(self.Y) // 10)).reshape(-1, 1)

        p_value, self.model_null = self._one_direction(xs, ys, self.faulty_x, self.faulty_y)
        p_value_alt, self.model_alt = self._one_direction(ys, xs, self.faulty_y, self.faulty_x)

        return p_value > self.significance_level, p_value, p_value_alt
