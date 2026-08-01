class DataQualityReport:

    def summarize(self, df):

        return {

            "rows": len(df),

            "missing":

            df.isna().sum().sum(),

            "duplicates":

            df.duplicated().sum()
        }