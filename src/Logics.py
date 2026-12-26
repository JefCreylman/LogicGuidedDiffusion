import math
import torch
from torch import nn

LOG2 = math.log(2.0)

class FuzzyLogic(nn.Module):
    @staticmethod
    # def log_not(x):
    #     return torch.log(1-torch.expm1(x))
    def log_not(x):
        x = x.clamp(max = -1e-7)
        return torch.where(
            x < -LOG2,
            torch.log1p(-torch.exp(x)),
            torch.log(-torch.expm1(x))
        )

    @staticmethod
    def log_and(x, y):
        return x + y

    @staticmethod
    def log_or(x, y):
        return torch.logaddexp(x, FuzzyLogic.log_not(x) + y)

    @staticmethod
    def log_me_or(x, y):
        return torch.logaddexp(x, y)


class AdvancedConstraints:
    @staticmethod
    def scrible(output, pixels, cls):
        loss = 0
        for pixel in pixels:
            log_p_pixel = output[:, cls, pixel[0], pixel[1]]
            loss = FuzzyLogic.log_and(log_p_pixel, loss)
        
        return loss

    @staticmethod
    def bounding_box(output, x1, y1, x2, y2, cls):
        box = output[:, cls, y1:y2+1, x1:x2+1]
        
        return FuzzyLogic.log_not(FuzzyLogic.log_not(box).sum(dim=(-2, -1)))

    @staticmethod
    def tight_bb(output, x1, y1, x2, y2, cls):
        box = output[:, cls, y1:y2+1, x1:x2+1]
        
        not_box = FuzzyLogic.log_not(box)
        
        col_or = FuzzyLogic.log_not(not_box.sum(dim=-2))
        
        row_or = FuzzyLogic.log_not(not_box.sum(dim=-1))
        
        return col_or.sum(dim=-1) + row_or.sum(dim=-1)

    '''
    @staticmethod
    def bounding_box(output, x1, y1, x2, y2, cls):
        loss = None
        for x in range(x1, x2+1):
            for y in range(y1, y2+1):
                log_p_pixel = output[:, cls, y, x]
                if loss is None:
                    loss = log_p_pixel
                else:    
                    loss = FuzzyLogic.log_or(log_p_pixel, loss)
        
        return loss
    
    @staticmethod
    def tight_bb(output, x1, y1, x2, y2, cls):
        loss = 0

        for x in range(x1, x2+1):
            col_loss = None
            for y in range(y1, y2+1):
                log_p_pixel = output[:, cls, y, x]
                if col_loss is None:
                    col_loss = log_p_pixel
                else:
                    col_loss = FuzzyLogic.log_or(log_p_pixel, col_loss)
            loss = FuzzyLogic.log_and(loss, col_loss)

        for y in range(y1, y2+1):
            row_loss = None 
            for x in range(x1, x2+1):
                log_p_pixel = output[:, cls, y, x]
                if row_loss is None:
                    row_loss = log_p_pixel
                else:
                    row_loss = FuzzyLogic.log_or(log_p_pixel, row_loss)
            loss = FuzzyLogic.log_and(loss, row_loss)
            
        return loss
    '''
