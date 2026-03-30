# install_r_packages.R
# Install required R packages for forecasting

install.packages("prophet", repos = "https://cloud.r-project.org/")
install.packages("plumber", repos = "https://cloud.r-project.org/")
install.packages("dplyr", repos = "https://cloud.r-project.org/")
install.packages("jsonlite", repos = "https://cloud.r-project.org/")
install.packages("forecast", repos = "https://cloud.r-project.org/")

cat("All packages installed successfully!\n")