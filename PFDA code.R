#PFDA assignment (Fong Chu Ni - TP078372)

# Load necessary packages
library(DataExplorer)
library(plyr)
library(dplyr)
options(scipen=999)
library(VIM)
library(ggplot2)
library(webr)
library(DescTools)
library(caret)
library(caTools)
library(randomForest)
library(vcd)


#import dataset
fileUrl= "C:\\Users\\user\\Downloads\\5. credit_risk_classification.csv"
df=read.csv(fileUrl)
df

View(df)
str(df)

plot_missing(df)

# check which variables have NA and is there any empty values that are not represented by NA 
sapply(df, function(x) any(x == ""))

# Replace empty values in other_payment_plans with NA
df$other_payment_plans = replace(df$other_payment_plans,df$other_payment_plans == "", NA)

# Check again is there any missing values that are not represented by NA
sapply(df, function(x) any(x == ""))

# Check missing values that are represented by the symbol NA
plot_missing(df) 



# Data Cleaning - MODE 

getmode = function(v){
  uniqv = unique(v)
  uniqv[which.max(tabulate(match(v,uniqv)))]
}

# checking_status 
unique(df$checking_status)
df$checking_status = replace(df$checking_status, is.na(df$checking_status), 
                             getmode(df$checking_status))

# credit_history 
unique(df$credit_history)
df$credit_history = replace(df$credit_history, is.na(df$credit_history), 
                            getmode(df$credit_history))

# purpose 
unique(df$purpose)
df$purpose = replace(df$purpose, is.na(df$purpose), 
                     getmode(df$purpose))

# property_magnitude 
unique(df$property_magnitude)
df$property_magnitude = replace(df$property_magnitude, is.na(df$property_magnitude), 
                                getmode(df$property_magnitude))

# other_payment_plans 
unique(df$other_payment_plans)
df$other_payment_plans = replace(df$other_payment_plans, is.na(df$other_payment_plans), 
                                 getmode(df$other_payment_plans))

# own_telephone 
unique(df$own_telephone)
df$own_telephone=replace(df$own_telephone, is.na(df$own_telephone),
                         getmode(df$own_telephone))

# foreign_worker 
unique(df$foreign_worker)
df$foreign_worker=replace(df$foreign_worker, is.na(df$foreign_worker),
                          getmode(df$foreign_worker))



# Data Cleaning - MEDIAN

# installment_commitment 
unique(df$installment_commitment)
df$installment_commitment = replace(df$installment_commitment,is.na(df$installment_commitment),
                                    median(df$installment_commitment, na.rm = TRUE))
df$installment_commitment = round(df$installment_commitment,2)

# credit amount 
unique(df$credit_amount)
df$credit_amount=round(df$credit_amount,2)
df$credit_amount=replace(df$credit_amount,is.na(df$credit_amount),
                         median(df$credit_amount,na.rm = TRUE))

# duration 
unique(df$duration)
df$duration=round(df$duration)
df$duration=replace(df$duration,is.na(df$duration),
                    median(df$duration,na.rm = TRUE))

# residence since 
unique(df$residence_since)
df$residence_since=round(df$residence_since)
df$residence_since=replace(df$residence_since,is.na(df$residence_since),
                           median(df$residence_since,na.rm = TRUE))

# age 
unique(df$age)
df$age=replace(df$age,is.na(df$age),
               median(df$age,na.rm = TRUE))
df$age=round(df$age)

median(df$age)

# existing credits
unique(df$existing_credits)
df$existing_credits=round(df$existing_credits)
df$existing_credits=replace(df$existing_credits,is.na(df$existing_credits),
                            median(df$existing_credits,na.rm = TRUE))

# num_dependent 
unique(df$foreign_worker)
df$num_dependents=round(df$num_dependents)
df$num_dependents=replace(df$num_dependents,is.na(df$num_dependents),
                          median(df$num_dependents,na.rm = TRUE))



# Data Cleaning - KNN(1)
# employment 
unique(df$employment)
df=kNN(df,variable="employment", k=5)

# personal_status 
unique(df$personal_status)
df=kNN(df,variable="personal_status", k=5)

# other_parties 
unique(df$other_parties)
df=kNN(df,variable="other_parties", k=5)

# housing 
unique(df$housing)
df=kNN(df,variable="housing", k=5)

# job 
unique(df$job)
df=kNN(df,variable="job", k=5)


# Remove the "imp" columns formed by KNN
df[c("employment_imp","personal_status_imp","other_parties_imp","housing_imp","job_imp")]=NULL




# Data Cleaning - KNN(2)

# savings_status 
unique(df$savings_status)

# Assume "no known savings" in saving_status = NA
df$savings_status = replace(df$savings_status,df$savings_status == "no known savings", NA)

# Select relevant variables that are most likely related to savings_status and create a dataset 
dataset=data.frame(df[,c(6,1,3,7)])
print(dataset)

# Use KNN imputation to fill the missing savings_status values
dataset_imputed = kNN(dataset, variable = "savings_status")
print(dataset_imputed)

# Replace the savings_status of original df with the imputed savings_status values
df$savings_status = dataset_imputed$savings_status



# Check again is there still any NA values
plot_missing(df) 


# Data visualization  (Fong Chu Ni – TP078372) 
# 3.2 Objective 2: To investigate the relationship between employment 
# duration and credit class. (Fong Chu Ni – TP078372) 

# 3.2.1 How do the years of employment affect the credit class? Are the years of 
# employment and the credit class associated? How strong is the relationship? 
# Pie-Donut chart
PieDonut(df, aes(x = employment, y = class),
         ratioByGroup = FALSE)

# Chi-squared test
chisq.test(df$employment,df$class)

# Cramer's V
CramerV(df$employment,df$class)

# 3.2.2 To find out why people without jobs have more good credit cases, 
# is it because they have more assets that they may pledge as security? 
# Mosaic Plot
# Find unemployed data
unemployed_data = df%>%
  filter(employment == "unemployed")

mosaic(structable(class~property_magnitude, data = unemployed_data), shade = T, 
       main="MosaicPlot: Property Ownership and Credit Class (Unemployed only)")

# Chi-squared test
chisq.test(unemployed_data$property_magnitude,unemployed_data$class)


# 3.2.3 Is there any effect towards the relationship between employment duration and 
# credit class when considering other variables such as job types? Will the prediction improve? 
# Stack Bar Chart
ggplot(df, aes(x = employment, fill = class))+  
  geom_bar(position = 'stack')+
  facet_wrap(~job)

# Logistic Regression
df$class = factor(df$class, levels = c("good", "bad"), labels = c("0","1"))
set.seed(123)
split = sample.split(df$class, SplitRatio = 0.8)
training_set = subset(df, split == T)
test_set = subset(df, split == F)
dim(df)
dim(training_set)
dim(test_set)

modelA = glm(class ~employment+job, training_set, family = binomial) 
summary(modelA)

pred_prob_test = predict(modelA, type = "response", test_set[,-21])
pred_class_test = ifelse(pred_prob_test > 0.5, 1, 0) 
confusionMatrix(table(pred_class_test, test_set$class))

# 3.2.4 Which model is the best fit by comparing simpler and more complex models?
# Likelihood Ratio Test
model1= glm(class~employment+property_magnitude+housing, data= df, family = binomial) 
summary(model1)

model2= glm(class~employment+property_magnitude+housing+job+other_parties, data= df, family = binomial)
summary(model2)

anova(model1, model2,test="Chisq") 


# 3.2.5 When all factors are taken into account, how is the prediction to the credit 
# class?  How important the employment duration in determining the credit class?
#Random Forest
rf_classifier = randomForest(x = training_set[-21], y = training_set$class, ntree = 500)

y_pred_rf = predict(rf_classifier, newdata = test_set[,-21])
confusion_matrix_rf = confusionMatrix(table(y_pred_rf, test_set$class))
confusion_matrix_rf

varImpPlot(rf_classifier)






