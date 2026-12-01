pkgname=sounddesigner
pkgver=1.1
pkgrel=1
pkgdesc='Batch voice cleanup, room echo reduction and loudness normalization'
arch=('any')
depends=('python' 'pyside6>=6.7' 'python-numpy>=2.0' 'python-scipy>=1.13' 'ffmpeg' 'xdg-utils')
source=('app.py' 'engine.py' 'gui.py' 'room_echo.py' 'sounddesigner.desktop' 'sounddesigner.png')
sha256sums=('8f87746d7ece44a42a67a1172f5e03fed3eae663336020082510f1a4cdf44148'
            'f815e7d62ccce218a8fc995ca7f4e34f35004a6f195c4fc7776a330e32726389'
            'f7c8dd5d64493452b0ee3bddf1e8115aa06ae0b843b966bfbac0ab24153f8df9'
            'a4a9f2eef220b990c0befd8894feae8744acafc4890ba306245c3fd1c6b32d9b'
            '312fb706c9ef91d4e919ba9ca8000e022d3eaf17b2dbf6a7295409f06ae94a65'
            '0143558a9a13ed61a6426da53a9dc9ef29be28787c217cf43a427ed71cfeacbe')

package() {
    local appdir="$pkgdir/usr/share/sounddesigner"
    local desktopdir="$pkgdir/usr/share/applications"
    local icondir="$pkgdir/usr/share/icons/hicolor/256x256/apps"
    install -d "$appdir" "$desktopdir" "$icondir" "$pkgdir/usr/bin"
    install -m755 "$srcdir/app.py" "$appdir/"
    install -m644 "$srcdir/engine.py" "$srcdir/gui.py" "$srcdir/room_echo.py" "$appdir/"
    install -m644 "$srcdir/sounddesigner.desktop" "$desktopdir/"
    install -m644 "$srcdir/sounddesigner.png" "$icondir/"
    ln -s ../share/sounddesigner/app.py "$pkgdir/usr/bin/sounddesigner"
}
