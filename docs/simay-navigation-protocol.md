# Schnittstelle zur Navigation auf dem Raspberry Pi

Vorschlag für Version 1 zwischen dem Drohnendienst von Integrated Sensors und Simays Navigation. Simays Programm liefert die Raumdaten, nimmt Ziele entgegen und meldet Ankunft und Rückkehr. Der Drohnendienst leitet die Raumdaten und Statusmeldungen an die Basisstation und die Bedienbefehle an Simays Programm weiter.

## Transport

Simays Programm betreibt einen Unix-Domain-Socket vom Typ `SOCK_STREAM`, zum Beispiel unter `/run/integrated-sensors/navigation.sock`. Der Drohnendienst verbindet sich als Client und hält die Verbindung für Befehle und Statusmeldungen offen. Wenn die Programme in getrennten Containern laufen, binden beide dasselbe Socket-Verzeichnis vom Pi ein. Der Pfad ist auf beiden Seiten konfigurierbar.

Die Nachrichten sind UTF-8-kodierte JSON-Objekte, jeweils eine Zeile mit abschließendem LF (`\n`). Der Empfänger puffert bis zum Zeilenende und verarbeitet dann genau diese Nachricht. Jede Nachricht enthält `"v":1` und einen `type`. Für v1 schlagen wir maximal 16 KiB pro Zeile vor.

## Raumdaten von Simays Programm

Simays Programm sendet `room` als erste Nachricht nach jedem Verbindungsaufbau. `size` enthält die Längen der drei Raumachsen. Jeder Eintrag in `beacons` enthält eine Kennung und eine 3D-Position. Beacon-Kennungen sind innerhalb des Raums eindeutig. Die `room_id` kennzeichnet genau diese Konfiguration. Ändert sich der Raum oder die Beacon-Anordnung, sendet Simays Programm vor der nächsten Mission eine neue Raumkonfiguration mit neuer Kennung.

Beispiel für einen Raum mit drei Beacons.

```json
{"v":1,"type":"room","room_id":"raum-a-v1","size":{"x":6.0,"y":4.0,"z":2.8},"beacons":[{"id":"b1","x":0.0,"y":0.0,"z":2.2},{"id":"b2","x":6.0,"y":0.0,"z":2.2},{"id":"b3","x":0.0,"y":4.0,"z":2.2}]}
```

Für v1 schlagen wir Meter für alle Maße und Koordinaten vor. Werte sind endliche Zahlen, Achsenlängen sind positiv. Ein Punkt liegt je Achse zwischen `0` und der jeweiligen Länge. `z=0` liegt am Boden und `z` wächst nach oben. Den physischen Ursprung und die Richtungen von `x` und `y` stimmen wir anhand der Beacon-Positionen ab.

Die Basisstation zeichnet daraus eine Draufsicht mit Raumgrenzen und Beacons. Der Pin bestimmt `x` und `y`. Das Startkommando braucht auch `z`. Für v1 bietet sich eine gemeinsam festgelegte Zielhöhe an, die die Oberfläche beim Pin anzeigt. Simays Programm prüft das vollständige Ziel und die `room_id` gegen die aktuelle Raumkonfiguration.

## Befehle vom Drohnendienst

Der Drohnendienst vergibt pro Mission eine eindeutige `mission_id` und pro Anfrage eine eindeutige `request_id`. Beide sind Strings, zum Beispiel UUIDs. Eine Mission läuft von der Annahme des Starts bis zum Ereignis `home` oder `failed`. Simays Programm bearbeitet jeweils eine Mission.

**Start zum gesetzten Pin**

```json
{"v":1,"type":"start","request_id":"req-1","mission_id":"mission-42","room_id":"raum-a-v1","goal":{"x":2.0,"y":1.5,"z":1.2}}
```

**Explizite Rückkehr nach `arrived`**

```json
{"v":1,"type":"return_home","request_id":"req-2","mission_id":"mission-42"}
```

Simays Programm speichert beim Start die Ausgangsposition für diese Mission. Die Rückkehr verwendet diese Position und braucht nur die Missions-ID.

**Aktuellen Status abfragen**

```json
{"v":1,"type":"get_status","request_id":"req-3"}
```

## Antworten und Ereignisse von Simays Programm

Jeder Start- oder Rückkehrbefehl erhält ein `ack` bei Annahme oder ein `error` bei Ablehnung. Die Antwort übernimmt `request_id` und `mission_id` aus dem Befehl. Das `ack` für einen angenommenen Befehl kommt vor dem zugehörigen Ereignis. Ereignisse enthalten die `mission_id`, damit die Basisstation sie der richtigen Mission zuordnet.

```jsonl
{"v":1,"type":"ack","request_id":"req-1","mission_id":"mission-42"}
{"v":1,"type":"event","mission_id":"mission-42","event":"arrived"}
{"v":1,"type":"ack","request_id":"req-2","mission_id":"mission-42"}
{"v":1,"type":"event","mission_id":"mission-42","event":"home"}
```

| Meldung | Bedeutung |
|---|---|
| `arrived` | Der Hinflug ist abgeschlossen. Die Basisstation gibt den Rückkehrbutton für diese Mission frei und wartet auf den Bediener. |
| `home` | Die gespeicherte Ausgangsposition wurde wieder erreicht. Die Mission ist abgeschlossen. Der Bediener kann einen neuen Pin setzen und mit neuer Missions-ID starten. |
| `failed` | Die angenommene Mission ist fehlgeschlagen. Das Ereignis enthält ein `error`-Objekt mit `code` und `message`. |

Eine Ablehnung gilt für den einzelnen Befehl. Beispiel für eine Rückkehranfrage vor Ankunft.

```json
{"v":1,"type":"error","request_id":"req-return-too-early","mission_id":"mission-42","error":{"code":"invalid_state","message":"The drone has not arrived."}}
```

Weitere vorgeschlagene Fehlercodes sind `room_mismatch`, `invalid_goal`, `unknown_mission`, `busy` und `not_ready`. Für eine gescheiterte Pfadsuche nach Annahme gibt es dieses Ereignis.

```json
{"v":1,"type":"event","mission_id":"mission-42","event":"failed","error":{"code":"no_path","message":"No route to the goal was found."}}
```

`get_status` liefert die aktuelle oder zuletzt beendete Mission. Die Antwort enthält `ready_for_start` und `mission`. Der Missionsstatus folgt dem Ablauf `start_accepted` → `arrived` → `return_accepted` → `home`. Bei einem Abbruch lautet der Status `failed` und `mission` enthält zusätzlich das Fehlerobjekt. `mission: null` bedeutet, dass Simays Programm aktuell keinen Missionsstatus kennt. `ready_for_start` gibt an, ob Simays Programm aktuell einen neuen Start annehmen kann. Beim Einstieg und nach einem Fehler verwendet die Basisstation diesen Wert für die Startfreigabe. Der Rückkehrbutton ist nur im Zustand `arrived` der aktuellen Mission verfügbar.

```json
{"v":1,"type":"status","request_id":"req-3","ready_for_start":false,"mission":{"mission_id":"mission-42","room_id":"raum-a-v1","state":"arrived","goal":{"x":2.0,"y":1.5,"z":1.2}}}
```

## Wiederverbindung und Wiederholungen

- Nach Empfang von `room` fragt der Drohnendienst `get_status` ab. So kennt er beim Einstieg den aktuellen Stand und erkennt nach einer Wiederverbindung auch eine zwischenzeitliche Ankunft oder Rückkehr.
- Wenn eine Antwort ausbleibt, verwendet eine Wiederholung dieselbe `request_id` und denselben Inhalt. Simays Programm liefert für bekannte Anfragen die ursprüngliche Antwort erneut. Pro `mission_id` wird jeder der beiden Befehle höchstens einmal ausgeführt.
- Geht der Missionsstatus beim Neustart von Simays Programm verloren, bleibt der Status in der Basisstation ungeklärt, bis der Bediener den Zustand geprüft hat. Ein erneuter Start erfordert einen neuen ausdrücklichen Bedienbefehl.

## Gemeinsam bestätigen

- **Raumkoordinaten** mit Einheit, physischem Ursprung und Achsenrichtung. Ein Beispieldatensatz mit den echten Beacon-Kennungen hilft bei der Prüfung.
- **Zielhöhe** für einen Pin in der Draufsicht und die Kriterien für `arrived` und `home`.
- **Socket-Pfad und Prozessstart** auf dem Pi sowie das gewünschte Verhalten von Simays Programm bei Verbindungsverlust und Neustart.
