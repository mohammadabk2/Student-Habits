# Terms

## Winsorization (Outlier Handling)

**Winsorization** caps extreme values at chosen percentiles instead of removing them.  

- Example: with 5th–95th percentile winsorization, values below the 5th are set to the 5th, and values above the 95th are set to the 95th.  
- This keeps **all data points (n=1000)** but reduces the effect of outliers.  

👉 Key idea: keep the dataset intact while limiting extreme influence.
