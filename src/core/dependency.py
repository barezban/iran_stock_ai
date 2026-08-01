class DependencyManager:

    """
    Validates pipeline dependencies.
    """

    @staticmethod
    def validate(stages):

        completed = set()

        for stage in stages:

            for dep in stage.dependencies:

                if dep not in completed:

                    raise ValueError(
                        f"{stage.name} depends on {dep}"
                    )

            completed.add(stage.name)