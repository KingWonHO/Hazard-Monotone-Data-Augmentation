# hyperparameters of a run, read from a yaml file
import yaml


# nested sections of the yaml file, reached as attributes (cfg.augmentation.ratio)
class Config(dict):
    # value of a setting
    def __getattr__(self, name):
        if name not in self:
            raise AttributeError('no setting named %r' % name)
        return self.wrap(self[name])

    # sections come back as a Config, also those inside a list
    @classmethod
    def wrap(cls, value):
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls.wrap(v) for v in value]
        return value

    # reads a yaml file
    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as fh:
            return cls(yaml.safe_load(fh))
