import QtQuick
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui

BarWidget {
  id: root
  moduleName: "ninmu.jaikooo"
  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  property bool popupOpen: false
  property bool liveBarEnabled: setting("live", false) === true
  property bool daemonOnline: false
  property bool braid: false
  property string modelName: ""
  property real decodeTps: 0
  property real memory: 0
  property real watts: 0
  property int slots: 0
  property int capacity: 0
  property bool controlFailed: false

  function close() { popupOpen = false }
  function launch(command) {
    close()
    if (bar) bar.run(command)
  }
  function refresh() {
    if (!health.running && !telemetry.running) health.running = true
  }
  function metric(n) {
    return typeof n === "number" && isFinite(n) && n > 0 && n < 1000000 ? n : 0
  }
  function update(d, isBraid) {
    if (!d || typeof d.model !== "string" || !d.model.trim() || d.model.length > 256) {
      daemonOnline = false
      return
    }
    braid = isBraid
    modelName = d.model.replace(/[\x00-\x1f\x7f]/g, " ").slice(0, 96)
    decodeTps = metric(d.decode_tps)
    memory = metric(d.vram_gib)
    watts = metric(d.watts)
    slots = metric(d.active_slots)
    capacity = metric(d.max_slots)
    daemonOnline = true
  }

  // Limit the transfer itself. Never follow redirects or pass the reply to a shell.
  component Probe: Process {
    id: probe
    required property string path
    signal received(var payload)
    command: ["curl", "-q", "--noproxy", "*", "--fail", "--silent", "--max-time", "2",
              "--max-filesize", "16384", "http://127.0.0.1:11434" + path]
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        let payload = null
        try { payload = JSON.parse(text) } catch (e) {}
        probe.received(payload)
      }
    }
  }

  Probe {
    id: health
    path: "/health"
    onReceived: d => {
      if (!d || d.status !== "ok") root.daemonOnline = false
      else if (d.engine === "jaikooo-braid") root.update(d, true)
      else telemetry.running = true
    }
  }
  Probe {
    id: telemetry
    path: "/api/telemetry"
    onReceived: d => root.update(d, false)
  }
  Process {
    id: control
    onExited: code => {
      root.controlFailed = code !== 0
      root.refresh()
    }
  }

  Timer {
    interval: root.popupOpen ? 2000 : 5000
    running: root.popupOpen || (root.liveBarEnabled && !root.underFullscreen)
    repeat: true
    triggeredOnStart: true
    onTriggered: root.refresh()
  }
  onPopupOpenChanged: if (popupOpen && liveBarEnabled) refresh()

  Commons.Translations { id: strings; directory: Qt.resolvedUrl("i18n") }

  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    text: root.liveBarEnabled && root.daemonOnline && !root.vertical && root.decodeTps > 0
          ? "󰚩 " + Commons.I18n.formatNumber(root.decodeTps, 0) + " t/s" : "󰚩"
    tooltipText: strings.t("tooltip")
    onPressed: mouseButton => {
      if (mouseButton === Qt.RightButton) root.launch("jaikooo-chat")
      else root.popupOpen = !root.popupOpen
    }
  }

  component Detail: Text {
    width: parent.width
    textFormat: Text.PlainText
    color: Commons.Color.popups.text
    font.family: Style.font.family
    font.pixelSize: Style.font.body
    elide: Text.ElideRight
  }

  PopupCard {
    id: popup
    anchorItem: root
    bar: root.bar
    owner: root
    open: root.popupOpen
    contentWidth: popup.fittedContentWidth(Style.space(340))
    contentHeight: popup.fittedContentHeight(column.implicitHeight)

    Column {
      id: column
      width: parent.width
      spacing: Style.space(8)

      Detail { text: strings.t("title"); font.bold: true; font.pixelSize: Style.font.subtitle }
      Detail {
        text: root.daemonOnline ? root.modelName
              : health.running || telemetry.running ? strings.t("checking") : strings.t("offline")
      }
      Detail {
        visible: root.daemonOnline
        text: root.braid
              ? strings.t("braid").arg(Commons.I18n.formatNumber(root.decodeTps, 1))
                .arg(Commons.I18n.formatNumber(root.slots)).arg(Commons.I18n.formatNumber(root.capacity))
              : strings.t("core").arg(Commons.I18n.formatNumber(root.decodeTps, 1))
                .arg(Commons.I18n.formatNumber(root.memory, 1)).arg(Commons.I18n.formatNumber(root.watts, 0))
      }
      Detail { visible: root.controlFailed; text: strings.t("controlError") }

      Flow {
        width: parent.width
        spacing: Style.space(4)
        Button {
          text: strings.t("chat")
          selected: true
          onClicked: root.launch("jaikooo-chat")
        }
        Button {
          text: strings.t("models")
          onClicked: root.launch("omarchy-launch-tui jaikooo-models list")
        }
        Button {
          text: strings.t("search")
          onClicked: root.launch("omarchy-launch-tui jaikooo-models search")
        }
        Button {
          enabled: !control.running && (root.daemonOnline || !(health.running || telemetry.running))
          text: root.daemonOnline ? strings.t("stop") : strings.t("start")
          onClicked: {
            root.controlFailed = false
            control.command = ["systemctl", "--user", root.daemonOnline ? "stop" : "start", "jaikooo.service"]
            control.running = true
          }
        }
        Button {
          visible: root.daemonOnline && !root.braid
          text: strings.t("web")
          onClicked: root.launch("omarchy-launch-browser http://127.0.0.1:11434/")
        }
        Button {
          text: strings.t("copy")
          onClicked: root.launch("printf %s http://127.0.0.1:11434/v1 | wl-copy")
        }
        Button {
          text: root.liveBarEnabled ? strings.t("disable") : strings.t("enable")
          onClicked: root.bar.run(root.liveBarEnabled
            ? "omarchy bar set ninmu.jaikooo live false --json"
            : "omarchy bar set ninmu.jaikooo live true --json")
        }
      }
    }
  }
}
