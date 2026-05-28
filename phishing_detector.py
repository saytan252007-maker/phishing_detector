from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# Email Dataset
emails = [

    # Phishing Emails
    "Congratulations you won a free lottery click here",
    "Verify your bank account immediately",
    "Login now to claim your reward",
    "Update your password using this link",
    "Urgent your account has been suspended",
    "Click this URL to win cash prize",
    "Free Amazon gift card available now",
    "Your payment failed verify account now",

    # Safe Emails
    "Team meeting scheduled tomorrow",
    "Please submit your assignment today",
    "Project presentation starts at 2 PM",
    "Lunch with client confirmed",
    "Happy birthday have a great day",
    "Your order has been delivered",
    "Monthly report attached below",
    "Class timetable updated"
]

# Labels
# 1 = Phishing
# 0 = Safe

labels = [
    1,1,1,1,1,1,1,1,
    0,0,0,0,0,0,0,0
]

# Convert text into vectors
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(emails)

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    labels,
    test_size=0.25,
    random_state=42
)

# Create model
model = MultinomialNB()

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("MODEL ACCURACY")
print("----------------")
print(accuracy)

# Confusion Matrix
print("\nCONFUSION MATRIX")
print("------------------")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nCLASSIFICATION REPORT")
print("-----------------------")
print(classification_report(y_test, y_pred))

# Test Email
test_email = [
    "Click here immediately to verify your bank password"
]

# Convert test email into vector
test_vector = vectorizer.transform(test_email)

# Predict email
prediction = model.predict(test_vector)

print("\nEMAIL TEST RESULT")
print("------------------")

if prediction[0] == 1:
    print("Phishing Email Detected")
else:
    print("Safe Email")