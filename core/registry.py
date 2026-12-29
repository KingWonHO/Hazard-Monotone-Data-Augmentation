# tables that let the yaml file and the command line choose which classes are built


# table from a name to a class
class Registry(dict):
    # decorator that adds a class under a name
    def register(self, name):
        # stores the class and tells it its name
        def add(cls):
            cls.name = name
            self[name] = cls
            return cls
        return add

    # object of the class registered under a name
    def build(self, name, *args, **kwargs):
        if name not in self:
            raise KeyError('unknown name %r, choose from %s' % (name, sorted(self)))
        return self[name](*args, **kwargs)


TRANSFORMS = Registry()      # stages of the cell transformation
OVERSAMPLERS = Registry()    # generators of positive windows
MODELS = Registry()          # warning models
EXPERIMENTS = Registry()     # steps that main.py can run
