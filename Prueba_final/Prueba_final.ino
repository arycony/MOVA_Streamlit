#include <WiFiS3.h>

char ssid[] = "TU_WIFI";
char pass[] = "TU_PASSWORD";

WiFiServer server(80);

const int sensorPin = A0;
const int fs = 2000;               // sampling frequency
const int durationSeconds = 2;     // start with 2 seconds for testing
const int totalSamples = fs * durationSeconds;

void setup() {
  Serial.begin(115200);
  delay(1000);

  pinMode(sensorPin, INPUT);

  Serial.println("Connecting to WiFi...");
  WiFi.begin(ssid, pass);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.println("Connected!");
  Serial.print("Arduino IP: ");
  Serial.println(WiFi.localIP());

  server.begin();
}

void loop() {
  WiFiClient client = server.available();

  if (client) {
    String request = client.readStringUntil('\r');
    client.flush();

    if (request.indexOf("GET /data") >= 0) {
      sendData(client);
    } else {
      sendHomePage(client);
    }

    delay(1);
    client.stop();
  }
}

void sendHomePage(WiFiClient client) {
  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: text/html");
  client.println("Connection: close");
  client.println();

  client.println("<html><body>");
  client.println("<h1>MOVA Arduino Server</h1>");
  client.println("<p>Use /data to acquire raw acoustic samples.</p>");
  client.println("</body></html>");
}

void sendData(WiFiClient client) {
  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: text/plain");
  client.println("Connection: close");
  client.println();

  client.print("fs,");
  client.println(fs);

  unsigned long samplePeriodMicros = 1000000UL / fs;
  unsigned long nextSampleTime = micros();

  for (int i = 0; i < totalSamples; i++) {
    int value = analogRead(sensorPin);
    client.println(value);

    nextSampleTime += samplePeriodMicros;
    while (micros() < nextSampleTime) {
      // wait until next sample
    }
  }
}
