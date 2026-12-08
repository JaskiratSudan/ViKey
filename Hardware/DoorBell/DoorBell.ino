const int LED4 = 4;

void setup() {
  pinMode(LED4, OUTPUT);
  digitalWrite(LED4, LOW);
  Serial.begin(115200);
}

void loop() {
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    if (command == "ON") {
      digitalWrite(LED4, HIGH);
    } else if (command == "OFF") {
      digitalWrite(LED4, LOW);
    }
  }
}