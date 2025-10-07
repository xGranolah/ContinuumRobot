#include <Arduino.h>
#include <WiFi.h>
#include <ESPAsyncWebServer.h>
#include <AccelStepper.h>
#include <TMCStepper.h>
#include <esp_task_wdt.h>

// --- Konfiguracja ---
const char* ssid = "ssid";
const char* password = "password";

AsyncWebServer server(80);
AsyncWebSocket ws("/ws");
bool is_moving = false;

unsigned long lastWiFiCheck = 0;
const long wifiCheckInterval = 10000; 
unsigned long lastHeartbeat = 0;
const long heartbeatInterval = 5000; 


unsigned long lastSerialReportTime = 0;
const long serialReportInterval = 500; 

// --- Watchdog ---
const int WDT_TIMEOUT = 60;

// ... Definicje pinów i obiekty silników
#define SHIELD1_ENABLE_PIN 40
#define SHIELD2_ENABLE_PIN 41
#define M1_STEP_PIN 5
#define M1_DIR_PIN 4
#define M2_STEP_PIN 15
#define M2_DIR_PIN 7
#define M3_STEP_PIN 18
#define M3_DIR_PIN 17
#define M4_STEP_PIN 46
#define M4_DIR_PIN 3
#define M5_STEP_PIN 11
#define M5_DIR_PIN 10
#define M6_STEP_PIN 13
#define M6_DIR_PIN 12
#define UART_BUS_1_PIN 47
#define UART_BUS_2_PIN 38

AccelStepper stepper1(AccelStepper::DRIVER, M1_STEP_PIN, M1_DIR_PIN);
AccelStepper stepper2(AccelStepper::DRIVER, M2_STEP_PIN, M2_DIR_PIN);
AccelStepper stepper3(AccelStepper::DRIVER, M3_STEP_PIN, M3_DIR_PIN);
AccelStepper stepper4(AccelStepper::DRIVER, M4_STEP_PIN, M4_DIR_PIN);
AccelStepper stepper5(AccelStepper::DRIVER, M5_STEP_PIN, M5_DIR_PIN);
AccelStepper stepper6(AccelStepper::DRIVER, M6_STEP_PIN, M6_DIR_PIN);
AccelStepper* steppers[] = {&stepper1, &stepper2, &stepper3, &stepper4, &stepper5, &stepper6};

#define R_SENSE 0.11f
HardwareSerial SerialBus1(1);
HardwareSerial SerialBus2(2);
TMC2209Stepper driver1(&SerialBus1, R_SENSE, 0b00);
TMC2209Stepper driver2(&SerialBus2, R_SENSE, 0b00);
TMC2209Stepper driver3(&SerialBus1, R_SENSE, 0b01);
TMC2209Stepper driver4(&SerialBus2, R_SENSE, 0b01);
TMC2209Stepper driver5(&SerialBus1, R_SENSE, 0b10);
TMC2209Stepper driver6(&SerialBus2, R_SENSE, 0b10);
TMC2209Stepper* drivers[] = {&driver1, &driver2, &driver3, &driver4, &driver5, &driver6};
uint16_t current_microsteps[6];

void apply_params(int motor_id, const char* params_string);
void checkWiFiConnection();
void sendHeartbeat();

void onWsEvent(AsyncWebSocket * server, AsyncWebSocketClient * client, AwsEventType type, void * arg, uint8_t *data, size_t len) {
  if (type == WS_EVT_CONNECT) {
    Serial.printf("Klient WebSocket #%u połączony z IP: %s\n", client->id(), client->remoteIP().toString().c_str());
    client->text("connected");
  } else if (type == WS_EVT_DISCONNECT) {
    Serial.printf("Klient WebSocket #%u rozłączony.\n", client->id());
  } else if (type == WS_EVT_DATA) {
    esp_task_wdt_reset();
    
    char msg[len + 1];
    memcpy(msg, data, len);
    msg[len] = '\0';
    String message(msg);

    int separatorIndex = message.indexOf(':');
    if (separatorIndex == -1) return;

    String event = message.substring(0, separatorIndex);
    String payload = message.substring(separatorIndex + 1);

    if (event == "command") {
      if (is_moving) {
        client->text("busy");
        return;
      }
      
      char buffer[100];
      payload.toCharArray(buffer, sizeof(buffer));
      char* token = strtok(buffer, ",");
      int i = 0;
      while(token != NULL && i < 6) {
        steppers[i]->moveTo(atol(token));
        token = strtok(NULL, ",");
        i++;
      }
      is_moving = true;
      client->text("command_received");
      
    } else if (event == "params") {
      char buffer[150];
      payload.toCharArray(buffer, sizeof(buffer));
      char* id_str = strstr(buffer, "id=");
      if (id_str != NULL) {
        int motor_id = atoi(id_str + 3);
        char* params_only = strchr(buffer, ',');
        if (params_only != NULL) {
          apply_params(motor_id, params_only + 1);
        }
      }
      client->text("params_applied");
      
    } else if (event == "ping") {
      client->text("pong");
      esp_task_wdt_reset();
    }
  }
}

void setup() {
    Serial.println("Robot Continuum - Start");
    Serial.begin(115200);
    delay(1000);

    esp_task_wdt_init(WDT_TIMEOUT, true);
    esp_task_wdt_add(NULL);
    Serial.println("Watchdog skonfigurowany");

    // Inicjalizacja portów UART dla sterowników TMC
    SerialBus1.begin(115200, SERIAL_8N1, UART_BUS_1_PIN, UART_BUS_1_PIN);
    SerialBus2.begin(115200, SERIAL_8N1, UART_BUS_2_PIN, UART_BUS_2_PIN);

    // Ustawienia sterowników i silników
    Serial.println("Konfiguracja silników...");
    for (int i = 0; i < 6; i++) {
        drivers[i]->begin(); 
        drivers[i]->toff(5); 
        drivers[i]->rms_current(1400); 
        drivers[i]->microsteps(16);
        current_microsteps[i] = 16; 
        drivers[i]->en_spreadCycle(false); 
        drivers[i]->pwm_autoscale(true);
        steppers[i]->setMaxSpeed(1000); 
        steppers[i]->setAcceleration(500);
        
        delay(50);
        esp_task_wdt_reset();
    }
    
    pinMode(SHIELD1_ENABLE_PIN, OUTPUT); 
    pinMode(SHIELD2_ENABLE_PIN, OUTPUT);
    digitalWrite(SHIELD1_ENABLE_PIN, LOW); 
    digitalWrite(SHIELD2_ENABLE_PIN, LOW);
    Serial.println("Silniki skonfigurowane");

    Serial.println("Łączenie z WiFi...");
    WiFi.mode(WIFI_STA);
    WiFi.begin(ssid, password);
    
    int wifi_attempts = 0;
    while (WiFi.status() != WL_CONNECTED && wifi_attempts < 30) { 
        delay(500); 
        Serial.print("."); 
        wifi_attempts++;
        esp_task_wdt_reset();
    }
    
    if (WiFi.status() == WL_CONNECTED) {
        Serial.println("\nPołączono z WiFi!");
        Serial.print("Adres IP: "); 
        Serial.println(WiFi.localIP());
        Serial.printf("Siła sygnału: %d dBm\n", WiFi.RSSI());
    } else {
        Serial.println("\nNie udało się połączyć z WiFi!");
        ESP.restart();
    }

    WiFi.setAutoReconnect(true);
    WiFi.persistent(true);

    // Inicjalizacja serwera WebSocket
    ws.onEvent(onWsEvent);
    server.addHandler(&ws);
    server.begin();
    
    Serial.println("Serwer WebSocket uruchomiony");
    Serial.println("Robot gotowy do pracy!");
    
    lastWiFiCheck = millis();
    lastHeartbeat = millis();
}

void loop() {
    esp_task_wdt_reset();
    
    if (millis() - lastWiFiCheck > wifiCheckInterval) {
        checkWiFiConnection();
        lastWiFiCheck = millis();
    }
    
    if (millis() - lastHeartbeat > heartbeatInterval) {
        sendHeartbeat();
        lastHeartbeat = millis();
    }

    ws.cleanupClients();

    bool any_motor_running = false;
    for (int i = 0; i < 6; i++) {
        if (steppers[i]->distanceToGo() != 0) {
            any_motor_running = true;
            steppers[i]->run(); 
        }
    }
    
    if (any_motor_running) {
        static unsigned long lastWdtReset = 0;
        if (millis() - lastWdtReset > 1000) {  
            esp_task_wdt_reset();
            lastWdtReset = millis();
            
            if (millis() - lastWdtReset > 10000) {  // Co 10s
                ws.textAll("still_moving");
            }
        }
    }

    if (is_moving && !any_motor_running) {
        is_moving = false;
        ws.textAll("move_complete");
        
        Serial.print("Final Steps: [");
        for (int i = 0; i < 6; i++) {
            Serial.print(steppers[i]->currentPosition());
            if (i < 5) Serial.print(", ");
        }
        Serial.println("]");
    }

    if (any_motor_running && (millis() - lastSerialReportTime > serialReportInterval)) {
        lastSerialReportTime = millis();
        Serial.print("Current Steps: [");
        for (int i = 0; i < 6; i++) {
            Serial.print(steppers[i]->currentPosition());
            if (i < 5) Serial.print(", ");
        }
        Serial.println("]");
        
        esp_task_wdt_reset();
    }
    
    delay(1); 
}

void checkWiFiConnection() {
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("WiFi rozłączone! Próba ponownego połączenia...");
        WiFi.reconnect();
        
        int attempts = 0;
        while (WiFi.status() != WL_CONNECTED && attempts < 10) {
            delay(500);
            esp_task_wdt_reset();
            attempts++;
            Serial.print(".");
        }
        
        if (WiFi.status() == WL_CONNECTED) {
            Serial.println("\nWiFi przywrócone!");
            Serial.printf("Siła sygnału: %d dBm\n", WiFi.RSSI());
        } else {
            Serial.println("\nNie udało się przywrócić WiFi. Restart...");
            ESP.restart();
        }
    }
}

void sendHeartbeat() {
    if (WiFi.status() == WL_CONNECTED && ws.count() > 0) {
        String heartbeat = "heartbeat:";
        heartbeat += millis();
        heartbeat += ",free_heap:";
        heartbeat += ESP.getFreeHeap();
        heartbeat += ",rssi:";
        heartbeat += WiFi.RSSI();
        
        ws.textAll(heartbeat);
    }
}

void apply_params(int motor_id, const char* params_string) {
    Serial.printf("\n--- Zmiana parametrów dla silnika: %d ---\n", motor_id);
    Serial.printf("Otrzymano parametry: %s\n", params_string);

    char buffer[150];
    strncpy(buffer, params_string, sizeof(buffer));
    buffer[sizeof(buffer) - 1] = '\0';

    for (char* command = strtok(buffer, ","); command != NULL; command = strtok(NULL, ",")) {
        char* value = strchr(command, '=');
        if (value == NULL) continue;

        *value = '\0';
        value++;

        auto apply_to_driver = [&](int id) {
            if (strcmp(command, "speed") == 0) {
                steppers[id]->setMaxSpeed(atof(value));
            } else if (strcmp(command, "accel") == 0) {
                steppers[id]->setAcceleration(atof(value));
            } else if (strcmp(command, "current") == 0) {
                drivers[id]->rms_current(atol(value));
            } else if (strcmp(command, "microsteps") == 0) {
                uint16_t new_mres = atol(value);
                if (new_mres > 0) {
                    drivers[id]->microsteps(new_mres);
                    current_microsteps[id] = new_mres;
                }
            }
        };

        if (motor_id == -1) {
            for (int i = 0; i < 6; i++) apply_to_driver(i);
        } else if (motor_id >= 0 && motor_id < 6) {
            apply_to_driver(motor_id);
        }
        
        delay(10);
        esp_task_wdt_reset();
    }
}