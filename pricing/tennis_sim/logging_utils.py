"""Use the caller's logging configuration."""
import logging


class ModelLogger(logging.LoggerAdapter):
    def table(self, title, rows, headers):
        self.info("%s: %s", title, headers)
        for row in rows:
            self.info("%s", row)


def setup_logger(name):
    return ModelLogger(logging.getLogger("tennis_sim." + name), {})
