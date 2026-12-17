#include <QGuiApplication>
#include <QTextStream>
#include <QIcon>
#include <QKeySequence>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QTimer>
#include <QUrl>

#include "backend.h"
#include "theme.h"
#include "translator.h"

int main(int argc, char *argv[]) {
    const quint16 port = qEnvironmentVariable("JAIKOOO_PORT", "11434").toUShort();
    if (!port) {
        QTextStream(stderr) << "Invalid JAIKOOO_PORT" << Qt::endl;
        return 2;
    }
    if (argc > 1) {
        QCoreApplication app(argc, argv);
        const QString arg = app.arguments().at(1);
        if (arg == "--version") {
            QTextStream(stdout) << CHAT_VERSION << Qt::endl;
            return 0;
        }
        if (arg != "--sanity" || argc != 2) {
            QTextStream(stderr) << "Usage: jaikooo-chat [--sanity | --version | --help]" << Qt::endl;
            return arg == "--help" ? 0 : 2;
        }
        Backend backend(port);
        QObject::connect(&backend, &Backend::checkResult, [](const QVariantMap &result) {
            QTextStream out(stdout);
            out << (result["ok"].toBool() ? "PASS  " : "FAIL  ") << result["name"].toString();
            if (result["ttft"].toDouble() >= 0)
                out << "  TTFT " << QString::number(result["ttft"].toDouble(), 'f', 1) << " ms  "
                    << QString::number(result["rate"].toDouble(), 'f', 1) << " tok/s";
            if (!result["error"].toString().isEmpty()) out << "  " << result["error"].toString();
            out << Qt::endl;
        });
        QObject::connect(&backend, &Backend::checksFinished, [](bool ok) { QCoreApplication::exit(ok ? 0 : 1); });
        backend.refresh(true);
        return app.exec();
    }
    QGuiApplication app(argc, argv);
    app.setApplicationName("jaikooo-chat");
    app.setApplicationVersion(CHAT_VERSION);

    // Matches the window to jaikooo.desktop, so the compositor (Wayland app_id)
    // and the launcher pick up the installed icon. The compiled-in copy covers
    // a run from build/, and needs qt6-svg's icon engine.
    app.setDesktopFileName("jaikooo");
    app.setWindowIcon(QIcon::fromTheme("jaikooo", QIcon(":/jaikooo.svg")));

    QQuickStyle::setStyle("Material");

    // Installed before anything is translated, and every qsTr() binding is
    // re-evaluated when the Omarchy language changes.
    Translator translator;
    app.installTranslator(&translator);

    Theme theme;
    Backend backend(port);

    QQmlApplicationEngine engine;
    QObject::connect(&translator, &Translator::changed, &engine, &QQmlEngine::retranslate);
    engine.rootContext()->setContextProperty("translator", &translator);
    engine.rootContext()->setContextProperty("theme", &theme);
    engine.rootContext()->setContextProperty("backend", &backend);
    engine.load(QUrl("qrc:/Main.qml"));
    if (engine.rootObjects().isEmpty())
        return 1;

    // `omarchy agent look app` runs the app offscreen with these set, to see
    // the window without a display: size it to OMARCHY_LOOK_SIZE when given,
    // press the keys in OMARCHY_LOOK_KEYS through the window's Shortcuts,
    // save it once it has settled, and quit.
    if (const QString shot = qEnvironmentVariable("OMARCHY_LOOK_SCREENSHOT"); !shot.isEmpty()) {
        const QStringList size = qEnvironmentVariable("OMARCHY_LOOK_SIZE").split('x');
        if (auto *window = qobject_cast<QQuickWindow *>(engine.rootObjects().constFirst()); window && size.size() == 2)
            window->resize(size[0].toInt(), size[1].toInt());
        const QStringList keys = qEnvironmentVariable("OMARCHY_LOOK_KEYS").split(' ', Qt::SkipEmptyParts);
        for (int i = 0; i < keys.size(); ++i) {
            QTimer::singleShot(800 + i * 300, &app, [&engine, key = QKeySequence(keys[i])] {
                for (QObject *shortcut : engine.rootObjects().constFirst()->findChildren<QObject *>()) {
                    if (qstrcmp(shortcut->metaObject()->className(), "QQuickShortcut") == 0
                        && shortcut->property("enabled").toBool()
                        && QKeySequence(shortcut->property("sequence").toString()) == key) {
                        QMetaObject::invokeMethod(shortcut, "activated");
                        break;
                    }
                }
            });
        }
        const int delay = qEnvironmentVariableIsSet("OMARCHY_LOOK_DELAY_MS") ? qEnvironmentVariableIntValue("OMARCHY_LOOK_DELAY_MS") : 1500;
        QTimer::singleShot(800 + keys.size() * 300 + delay, &app, [&engine, shot] {
            if (auto *window = qobject_cast<QQuickWindow *>(engine.rootObjects().constFirst()))
                window->grabWindow().save(shot);
            QCoreApplication::quit();
        });
    }

    return app.exec();
}
