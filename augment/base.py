# interface of the stages of the cell transformation


# one stage of the cell transformation
class Transform:
    # cfg: the section of the stage in the yaml file; pipeline: the HMA object that owns the stage
    def __init__(self, cfg, pipeline):
        self.cfg = cfg
        self.pipeline = pipeline

    # quantities taken from the training records of a split
    def fit(self, records, split):
        pass

    # sets the parameters of one transformed record
    def apply(self, new):
        raise NotImplementedError

    # temperature values of the transformed record
    def values(self, new, T):
        return T
