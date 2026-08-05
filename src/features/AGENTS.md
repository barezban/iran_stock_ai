# src/features/AGENTS.md

## Feature Generators rules


- The end result should be a maintainable, extensible codebase suitable for daily operation and future research, so you should follow the below standards:
	-Object-oriented architecture
	-Type hints throughout
	-Complete documentation
	-Unit tests
	-Configuration-driven parameters
	-Cache-Centered modules
	-Modular feature pipeline
	-Parallel processing for 600 stocks
	-Optimized memory usage

- Each feature generator module should generate compact, orthogonal, and machine-learning-friendly features.
- For machine learning, binary signals discard valuable information. Instead, the Feature generator should generate continuous signal-strength features that encode both the direction and the confidence of the signal. 
- Feature Generator modules should transform raw features into ML-friendly representations in order to:
	-distributions become more stationary,
	-extreme values are reduced,
	-features become comparable across stocks.

- Implement each feature generator module, iteratively based on the following architecture:


	XXXFeature.py

		Iteration 1
    			Infrastructure
    			Configuration
   			 Cache
   			 Validation
   			 Utilities

		Iteration 2
    			Group A Features

		Iteration 3
    			Group B Features

		Iteration 4
    			Group C Features

		Iteration 5
    			Group D Features

		Iteration 6
    			Group E Features

		Iteration 7
    			Group F Features

		Iteration 8
    			XXX  Intelligence

- The structure of each feature generator module should look likes the following template:


XXXFeature.py

	""" 
		Header
	""" 
	###############################################
 	# Imports
	############################################### 

	from __future__ import annotations

	from typing import Optional 

	import numpy as np 

	import pandas as pd 

	from config.constants import ( OPEN, HIGH, LOW, CLOSE, FINAL )
 
	from .base import ( BaseFeatureGenerator, FeatureContext, FeatureMetadata, ) 
 
	...

	###############################################
 	# Configuration 
	############################################### 

	@dataclass(slots=True) 
	class XXXConfig: 
		enabled: bool = True
		copy: bool = True
		fillna: bool = False
		dtype: str = "float32"

		pass

	#######################################################################
	# Cache
	#######################################################################

	@dataclass(slots=True)
	class XXXCache:		
		pass

	####################################################################
	 # Generator 
	################################################################### 

	class XXXFeature(BaseFeatureGenerator): 

		def __init__(
 			self, 
			config: XXXConfig | None = None, 
		) -> None: 
			metadata = FeatureMetadata(...) 
			super().__init__(metadata ) 
			self.config = config or XXXConfig() 
	
			pass

		#########################################################################
 		# Validation 
		######################################################################### 

		def _validate( self, df: pd.DataFrame, ) -> None: 
			pass

		#######################################################################
 		# Cache Builder 
		####################################################################### 
	
    		@staticmethod
    		def _build_cache(
        		df: pd.DataFrame,
    		) -> XXXCache:
			pass
	
		######################################################################## 
		# Public API 
		######################################################################## 

		def transform(
			self, 
			df: pd.DataFrame, 
		) -> pd.DataFrame: 
			self._validate(df) 
			data = df.copy() if self.config.copy else df
			cache = self._build_cache(data) 
		
			pass

		########################################################################### 
		# Feature Generation Iterations 
		########################################################################### 

			if self.config.group_a: 
				data = self.group_a(data, cache)
	
			if self.config.group_b: 
				data = self.group_b(data, cache) 

			if self.config.group_c: 
				data = self.group_c(data, cache) 

			if self.config.group_d:
				data = self.group_d(data, cache) 

			if self.config.group_e: 
				data = self.group_e(data, cache)

			if self.config.group_f: 
				data = self.group_f(data, cache) 
	
			if self.config.fillna: 
				data = self._fill_missing(data) return data 

			Return data

		###########################################################################
		# Utility Functions
		###########################################################################


		########################################################################### 
		# Implement the Feature Generation Iterations 	
		########################################################################### 


